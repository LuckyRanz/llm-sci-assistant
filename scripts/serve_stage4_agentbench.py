"""Serve one verified checkpoint on loopback and run the unchanged SciGraph AgentBench grader."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from multitask_protocol import ROOT, load_json, weight_digest


@contextmanager
def local_model(model, adapter, report, name):
    import requests
    import yaml
    # The service and grader run on the same machine; starting a new server never replaces an existing service.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    spec=load_json(report)["run"]
    if weight_digest(model) != spec["weights"] or (weight_digest(adapter,True) if adapter else None) != spec["adapter"]:
        raise ValueError("AgentBench checkpoint differs from the offline evaluation")
    cfg={"model_name_or_path":str(model.resolve()), "finetuning_type":"lora", "template":"qwen",
         "infer_backend":"huggingface", "infer_dtype":spec["dtype"].split(".")[-1]}
    if adapter:
        cfg["adapter_name_or_path"]=str(adapter.resolve())
    path=report.parent/"agent_server.yaml"
    path.write_text(yaml.safe_dump(cfg),encoding="utf-8")
    endpoint=f"http://127.0.0.1:{port}/v1"
    env=dict(os.environ,API_MODE="openai",API_HOST="127.0.0.1",API_PORT=str(port),API_KEY="",API_MODEL_NAME=name,
             API_VERBOSE="0",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    logpath=report.parent/"agent_server.log"
    with logpath.open("a",encoding="utf-8") as log:
        proc=subprocess.Popen([sys.executable,str(ROOT/"scripts/stage4_qwen_api.py"),str(path)],cwd=ROOT,
                              stdout=log,stderr=subprocess.STDOUT,env=env)
        try:
            deadline=time.monotonic()+600
            while time.monotonic()<deadline:
                if proc.poll() is not None:
                    raise RuntimeError("Model server exited; see "+str(logpath))
                try:
                    r=requests.get(endpoint+"/models",timeout=2)
                    if r.ok and name in {m["id"] for m in r.json()["data"]}:
                        break
                except requests.ConnectionError:
                    pass
                except requests.Timeout:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Timed out loading weights; see "+str(logpath))
            yield endpoint
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--adapter",type=Path)
    p.add_argument("--data",type=Path,default=ROOT/"data/agent_eval_benchmark.json")
    args=p.parse_args()
    report=args.report.resolve()
    arm=load_json(report)["run"]
    name=f"scigraph-{arm['arm']}-{(arm['adapter'] or arm['weights'])[:12]}"
    with local_model(args.model,args.adapter,report,name) as endpoint:
        subprocess.run([sys.executable,str(ROOT/"scripts/eval_stage4_agentbench.py"),"--report",str(report),
                        "--url",endpoint,"--data",str(args.data.resolve())],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
