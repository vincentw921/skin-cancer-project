from fileinput import filename
import trackio as wandb

# Logger class:
# Log to file, trackio, and stdout
# Takes in a config, which is a dict of:
# { "file": True, "trackio": True, "stdout": True }
class Logger:
    def __init__(self, config, train_info):
        self.config = config
        self.train_info = train_info
        
        epochs = train_info.get("epochs", 0)
        batch_size = train_info.get("batch_size", 0)
        model = train_info.get("model", "unknown")
        
        if self.config.get("file"):
            self.filename = self.config.get("filename", "training.log")
            self.file = open(self.filename, 'w')
            self.file.write(f"Training with {epochs} epochs, batch size {batch_size}, "
                 f"learning rate, model {model.__class__.__name__}\n")
            self.file.flush()
        if self.config.get("trackio"):
            wandb.init(project="HAM10000_Classification",
                config={
                    "epochs": epochs,
                    "batch_size": batch_size,
                    # "learning_rate": optimizer.param_groups[0]['lr'],
                    "model": model.__class__.__name__,
                })

    def write(self, message, flush=True):
        if self.config.get("stdout"):
            print(message, flush=flush)
        if self.config.get("file"):
            self.file.write(message)
            if flush:
                self.file.flush()
    
    def write_dict(self, info_dict, flush=True):
        message = ", ".join([f"{k}: {v}" for k, v in info_dict.items()]) + "\n"
        self.write(message, flush=flush)
        if self.config.get("trackio"):
            wandb.log(info_dict)

    def close(self):
        if self.config.get("file"):
            self.file.flush()
            self.file.close()
        if self.config.get("trackio"):
            wandb.finish()