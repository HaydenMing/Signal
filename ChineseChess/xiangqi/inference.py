"""Run checkpoint loading and move selection outside the Qt GUI thread."""

from PyQt5.QtCore import QObject, QRunnable, QThreadPool, Qt, pyqtSignal


class JobSignals(QObject):
    done = pyqtSignal(object, str)


class Job(QRunnable):
    def __init__(self, task, receiver):
        super().__init__()
        self.task = task
        self.signals = JobSignals()
        self.signals.done.connect(receiver, Qt.QueuedConnection)

    def run(self):
        try:
            result = self.task()
        except Exception as error:
            self.signals.done.emit(None, str(error) or type(error).__name__)
        else:
            self.signals.done.emit(result, "")


def background(task, receiver):
    QThreadPool.globalInstance().start(Job(task, receiver))


def load_neural_agent(path, simulations, device="cpu"):
    from .game import Game
    from .learning.encoding import LearningRules, SearchState
    from .learning.network import NeuralAgent, load_checkpoint

    if simulations < 0:
        raise ValueError("搜索次数不能小于 0")
    if device == "directml":
        import torch_directml

        if not torch_directml.device_count():
            raise RuntimeError("未检测到支持 DirectML 的 GPU，请选择 CPU。")
        target = torch_directml.device()
        model, epoch = load_checkpoint(path, target)
        agent = NeuralAgent(model, simulations)
        agent.epoch = epoch
        agent.device_name = torch_directml.device_name(0).rstrip("\x00") + " · DirectML"
    else:
        agent = NeuralAgent.from_checkpoint(path, simulations=simulations, device=device)
        agent.device_name = str(agent.evaluate.device).upper()

    request = Game(rules=LearningRules()).request_move()
    agent.evaluate([(SearchState.from_snapshot(request.snapshot), request.legal_moves)])
    return agent
