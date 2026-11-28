"""Keep each native inference backend on one thread in an isolated process."""

import faulthandler
from multiprocessing import get_context
import os
from pathlib import Path
from threading import Lock
import traceback


def _serve(connection, path, simulations, device):
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    log_path = Path(__file__).resolve().parent.parent / "logs" / "inference.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        faulthandler.enable(file=log)
        try:
            from .inference import load_neural_agent

            agent = load_neural_agent(path, simulations, device)
            connection.send(("ready", (agent.epoch, agent.device_name)))
            while True:
                request = connection.recv()
                if request is None:
                    return
                try:
                    connection.send(("move", agent.choose_move(request)))
                except Exception as error:
                    traceback.print_exc(file=log)
                    log.flush()
                    connection.send(("error", str(error) or type(error).__name__))
        except (EOFError, BrokenPipeError):
            pass
        except Exception as error:
            traceback.print_exc(file=log)
            log.flush()
            connection.send(("error", str(error) or type(error).__name__))
        finally:
            connection.close()
            faulthandler.disable()


class ProcessAgent:
    """Expose Agent.choose_move while owning the worker's lifetime explicitly."""

    def __init__(self, path, simulations, device):
        context = get_context("spawn")
        self._connection, self._child_connection = context.Pipe()
        self._process = context.Process(target=_serve,
                                        args=(self._child_connection, Path(path), simulations, device),
                                        daemon=True)
        self._lock = Lock()
        self._lifecycle_lock = Lock()
        self._closed = False

    def load(self):
        try:
            with self._lifecycle_lock:
                if self._closed:
                    raise RuntimeError("模型加载已取消")
                self._process.start()
                self._child_connection.close()
            self.epoch, self.device_name = self._receive(90)
        except Exception:
            self.close()
            raise
        return self

    def _receive(self, timeout):
        try:
            if not self._connection.poll(timeout):
                self.close()
                raise TimeoutError("模型响应超时，请选择 CPU 或重新加载模型。")
            kind, result = self._connection.recv()
        except (EOFError, OSError) as error:
            raise RuntimeError("模型进程已退出，请重新加载模型或选择 CPU。详情见 logs/inference.log。") from error
        if kind == "error":
            raise RuntimeError(result)
        return result

    def choose_move(self, request):
        with self._lock:
            if self._closed:
                raise RuntimeError("模型进程已关闭")
            try:
                self._connection.send(request)
            except (BrokenPipeError, OSError) as error:
                raise RuntimeError("模型进程已退出，请重新加载模型。") from error
            return self._receive(180)

    def close(self):
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            if self._process.pid is not None:
                if self._process.is_alive():
                    self._process.terminate()
                self._process.join(timeout=0.2)
            self._connection.close()
            self._child_connection.close()
