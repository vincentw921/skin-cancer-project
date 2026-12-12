import os


class MetricsLogger:
    """Tees evaluation-metric messages to stdout and to a file in the visualization output dir."""

    def __init__(self, output_dir, filename="metrics.log"):
        os.makedirs(output_dir, exist_ok=True)
        self.path = os.path.join(output_dir, filename)
        self._file = open(self.path, "w")

    def log(self, message=""):
        print(message)
        self._file.write(str(message) + "\n")
        self._file.flush()

    def close(self):
        self._file.close()
