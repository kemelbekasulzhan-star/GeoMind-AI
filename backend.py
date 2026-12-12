"""GeoMind desktop sidecar entry point."""
import argparse
import hashlib
import hmac
import html
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import socket
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent / "backend" / "app"))
from agent import LocalAgent
from storage import Store, now, uid
from jobs import Jobs
from deletion import Confirmation, cleanup, delete_project


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200, pattern=r"\S")
    description: str = Field(default="", max_length=5000)


class PatchIn(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200, pattern=r"\S")
    description: str | None = Field(default=None, max_length=5000)
    archived: bool | None = None


class RunIn(BaseModel):
    kind: str
    dataset_id: str | None = None
    params: dict = Field(default_factory=dict)


class Preferences(BaseModel):
    project: str | None = Field(default=None,max_length=256)
    page: str | None = Field(default=None,max_length=60)
    lang: str | None = Field(default=None,pattern=r"^(en|ru)$")
    light: bool | None = None
    expert: bool | None = None
    dense: bool | None = None
    model: str | None = Field(default=None,max_length=256)
    scale: float | None = Field(default=None,gt=0,le=300)


class AgentIn(BaseModel):
    model: str = Field(min_length=1,max_length=256)
    message: str = Field(min_length=1,max_length=4000)


class ReviewIn(BaseModel):
    run_id: str
    note: str = Field(max_length=4000)
    decision: str = Field(min_length=1,max_length=150)


def digest(path):
    with open(path,"rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def compute(path, kind, params, outdir, datasets):
    from analytics import analyze, cross_check
    if kind == "crosscheck":
        return cross_check(datasets)
    return analyze(path,kind,params,outdir)


def create_app(root, token, ui=None, llama_port=None):
    if not token:
        raise ValueError("GEOMIND_TOKEN required")
    store = Store(root)
    agent = LocalAgent(store, llama_port)
    cleanup(store)
    jobs = Jobs(store)

    @asynccontextmanager
    async def lifespan(_):
        yield
        jobs.close()

    app = FastAPI(docs_url=None,redoc_url=None,openapi_url=None,lifespan=lifespan)
    app.add_middleware(CORSMiddleware,allow_origins=["tauri://localhost","http://tauri.localhost","https://tauri.localhost"],allow_methods=["GET","POST","PATCH"],allow_headers=["authorization","content-type"])

    @app.middleware("http")
    async def authenticate(req: Request, nxt):
        if req.method in ("POST","PATCH"):
            length=req.headers.get("content-length")
            if length is None:
                return JSONResponse({"detail":"Требуется Content-Length"},status_code=411)
            if not length.isdecimal() or int(length)>2*1024**3+65536:
                return JSONResponse({"detail":"Превышен предел объёма запроса"},status_code=413)
        path = req.url.path
        public = path in ("/","/index.html","/favicon.ico") or path.startswith("/assets/")
        if not public and req.method != "OPTIONS":
            presented=req.headers.get("authorization","")
            if not hmac.compare_digest(presented.encode(), ("Bearer "+token).encode()):
                return JSONResponse({"detail":"Недействительный ключ локального сеанса"},status_code=401)
        response = await nxt(req)
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["Referrer-Policy"]="no-referrer"
        return response

    @app.post("/shutdown")
    def shutdown():
        app.state.stop()
        return {"status":"stopping"}

    @app.get("/health")
    def health():
        return {"status":"ok","engine":"GeoMind","version":"0.1","storage_path":str(store.root.resolve()),"python_version":platform.python_version()}

    @app.get("/preferences")
    def preferences():
        with store.connect() as db:
            return {k:json.loads(v) for k,v in db.execute("SELECT key,value FROM preferences")}

    @app.patch("/preferences")
    def save_preferences(data:Preferences):
        with store.connect() as db:
            db.executemany("INSERT OR REPLACE INTO preferences VALUES (?,?)",[(k,json.dumps(v)) for k,v in data.model_dump(exclude_none=True).items()])
        return preferences()

    @app.get("/models")
    def models():
        return agent.models()

    @app.get("/projects")
    def projects():
        return store.projects()

    @app.post("/projects")
    def create_project(data:ProjectIn):
        return store.create(data.name.strip(),data.description)

    @app.post("/projects/import")
    def import_project(file:UploadFile=File(...)):
        from transport import read_archive
        return read_archive(store,file.file)

    @app.post("/projects/{pid}/delete")
    def remove(pid:str, data:Confirmation):
        return delete_project(store,jobs,pid,data.confirm_name)

    @app.post("/projects/{pid}/duplicate")
    def duplicate(pid:str):
        from tempfile import TemporaryFile
        from transport import write_archive,read_archive
        with TemporaryFile() as tmp:
            write_archive(store,pid,tmp)
            tmp.seek(0)
            return read_archive(store,tmp,store.base(pid)["name"]+" (копия)")

    @app.get("/projects/{pid}/export")
    def export(pid:str):
        from starlette.background import BackgroundTask
        from fastapi.responses import FileResponse
        from tempfile import NamedTemporaryFile
        from transport import write_archive
        store.base(pid)
        with NamedTemporaryFile(suffix=".geomind",delete=False) as tmp:
            dest=Path(tmp.name)
        try:
            write_archive(store,pid,dest)
        except Exception:
            dest.unlink(missing_ok=True)
            raise
        return FileResponse(dest,filename=f"{pid}.geomind",background=BackgroundTask(dest.unlink,missing_ok=True))

    @app.get("/projects/{pid}")
    def project(pid:str):
        return store.project(pid)

    @app.patch("/projects/{pid}")
    def patch(pid:str, data:PatchIn):
        return store.patch(pid,data.model_dump(exclude_none=True))

    @app.post("/projects/{pid}/datasets")
    def upload(pid:str, file:UploadFile=File(...), kind:str=Form("")):
        from validation import inspect_file
        store.base(pid)
        name=Path(file.filename or "").name
        suffix=Path(name).suffix.lower()
        supported={".sgy":"seismic",".segy":"seismic",".las":"well",".csv":"well",".jpg":"seismic",".jpeg":"seismic",".png":"seismic"}
        if suffix not in supported:
            raise HTTPException(422,"Неподдерживаемый формат файла")
        infer=not kind
        kind=kind or supported[suffix]
        if kind not in ("well","seismic","forecast"):
            raise HTTPException(422,"Неизвестный тип источника")
        if suffix != ".csv" and kind != supported[suffix]:
            raise HTTPException(422,"Выбранный анализ несовместим с расширением файла")
        data=dict(id=uid(), name=name, kind=kind, created_at=now(), version=1,source="Локальный импорт")
        path=store.blob(pid,data)
        path.parent.mkdir(parents=True,exist_ok=True)
        size=0
        hasher=hashlib.sha256()
        try:
            with path.open("xb") as out:
                while chunk:=file.file.read(1024*1024):
                    size+=len(chunk)
                    if size > (2*1024**3 if kind=="seismic" else 64*1024**2):
                        raise HTTPException(413,"Превышен предел объёма файла")
                    hasher.update(chunk)
                    out.write(chunk)
            passport=inspect_file(path,kind)
            if infer and suffix==".csv" and passport.get("date_column") and not passport.get("depth_column"):
                data["kind"]="forecast"
                passport=inspect_file(path,"forecast")
            data.update(size=size,sha256=hasher.hexdigest(),passport=passport)
            return store.add(pid,"datasets",data)
        except Exception as exc:
            path.unlink(missing_ok=True)
            if isinstance(exc,HTTPException):
                raise
            raise HTTPException(422,f"Ошибка импорта: {exc}") from exc

    def execute(job,rid,pid,data,replay_of=None,prior_sources=None):
        store.base(pid)
        if data.kind not in ("crosscheck","well","forecast","seismic"):
            raise HTTPException(422,"Неизвестный анализ")
        cross=data.kind=="crosscheck"
        if cross:
            selected=data.params.get("dataset_ids")
            if prior_sources is not None:
                selected=[s["id"] for s in prior_sources]
            if selected is None:
                sources=store.records(pid,"datasets")
            else:
                if not isinstance(selected,list) or not selected or not all(isinstance(s,str) for s in selected) or len(set(selected))!=len(selected):
                    raise HTTPException(422,"Выберите уникальные источники текущего проекта")
                sources=[store.get(pid,"datasets",sid) for sid in selected]
        else:
            sources=[store.get(pid,"datasets",data.dataset_id)]
            if data.kind != sources[0]["kind"]:
                raise HTTPException(422,"Источник несовместим с анализом")
        for d in sources:
            path=store.blob(pid,d)
            if not path.is_file() or digest(path)!=d["sha256"]:
                raise HTTPException(409,"Исходный файл отсутствует или контрольная сумма изменилась")
        job.check()
        job.update(stage="computing")
        outdir=store.root / pid / "models" / rid
        outdir.mkdir(exist_ok=False,parents=True)
        try:
            result=job.compute(compute,(None if cross else store.blob(pid,sources[0]),data.kind,data.params,outdir,sources if cross else []),outdir)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(422,f"Ошибка анализа: {exc}") from exc
        import numpy, pandas, sklearn
        env={"python":platform.python_version(),"numpy":numpy.__version__,"pandas":pandas.__version__,"scikit-learn":sklearn.__version__}
        with job.lock:
            job.check()
            return store.add(pid,"runs",dict(id=rid,created_at=now(),kind=data.kind,params=data.params,
            dataset_id=None if cross else data.dataset_id,result=result,replay_of=replay_of,
            sources=[{"id":d["id"],"sha256":d["sha256"]} for d in sources],environment=env))

    @app.post("/projects/{pid}/jobs")
    def queue(pid:str,data:RunIn):
        return jobs.submit(pid,data.model_dump(),lambda job,rid:execute(job,rid,pid,data),background=True)

    @app.get("/projects/{pid}/jobs")
    def list_jobs(pid:str):
        store.base(pid)
        return store.records(pid,"jobs")

    @app.get("/projects/{pid}/jobs/{jid}")
    def job_status(pid:str,jid:str):
        return store.get(pid,"jobs",jid)

    @app.post("/projects/{pid}/jobs/{jid}/cancel")
    def cancel(pid:str,jid:str):
        return jobs.cancel(pid,jid)

    @app.post("/projects/{pid}/runs")
    def run(pid:str,data:RunIn):
        return jobs.submit(pid,data.model_dump(),lambda job,rid:execute(job,rid,pid,data))

    @app.post("/projects/{pid}/runs/{rid}/replay")
    def replay(pid:str,rid:str):
        old=store.get(pid,"runs",rid)
        data=RunIn(**old)
        return jobs.submit(pid,dict(**data.model_dump(),replay_of=rid),lambda job,new_id:execute(job,new_id,pid,data,rid,old["sources"]))

    @app.post("/projects/{pid}/reviews")
    def review(pid:str,data:ReviewIn):
        store.get(pid,"runs",data.run_id)
        return store.add(pid,"reviews",dict(id=uid(),created_at=now(),**data.model_dump()))

    @app.post("/projects/{pid}/agent")
    def ask(pid:str,data:AgentIn):
        store.base(pid)
        audit=[]
        try:
            response=agent.execute(pid,data.model,data.message,audit)
        except HTTPException as exc:
            store.add(pid,"agent_history",dict(id=uid(),created_at=now(),**data.model_dump(),calls=audit,error=exc.detail))
            raise
        return store.add(pid,"agent_history",dict(id=uid(),created_at=now(),**data.model_dump(),**response))

    @app.get("/projects/{pid}/report",response_class=HTMLResponse)
    def report(pid:str):
        from reporting import render_report
        return render_report(store.project(pid))

    if ui and Path(ui).is_dir():
        app.mount("/",StaticFiles(directory=ui,html=True),name="ui")
    return app


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--port",type=int,default=0)
    args.add_argument("--data-dir",default=str(Path(os.environ.get("LOCALAPPDATA",Path.home())) / "GeoMind AI"/"Projects"))
    config=args.parse_args()
    app=create_app(config.data_dir,os.environ.get("GEOMIND_TOKEN"),os.environ.get("GEOMIND_UI_DIR"),os.environ.get("GEOMIND_LLAMA_PORT"))
    class Server(uvicorn.Server):
        async def startup(self,sockets=None):
            await super().startup(sockets)
            if self.started:
                print(f"GEOMIND_READY {sockets[0].getsockname()[1]}",flush=True)
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1",config.port))
        server=Server(uvicorn.Config(app,log_level="warning",access_log=False))
        app.state.stop=lambda: setattr(server,"should_exit",True)
        parent=os.environ.get("GEOMIND_PARENT_PID")
        if parent and os.name=="nt":
            import threading
            import ctypes
            from ctypes import wintypes
            kernel=ctypes.WinDLL("kernel32",use_last_error=True)
            kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
            kernel.OpenProcess.restype=wintypes.HANDLE
            kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
            kernel.CloseHandle.argtypes=[wintypes.HANDLE]
            handle=kernel.OpenProcess(0x00100000,False,int(parent))
            if not handle:
                raise RuntimeError("Desktop controller no longer available")
            def watch():
                kernel.WaitForSingleObject(handle,0xffffffff)
                kernel.CloseHandle(handle)
                app.state.stop()
            threading.Thread(target=watch,daemon=True).start()
        server.run(sockets=[sock])


if __name__=="__main__":
    multiprocessing.freeze_support()
    main()









