
class EarlyStopper:
    def __init__(self, patience: int = 5):
        if type(patience) is not int or patience < 1:
            raise ValueError("EarlyStopper patience must be a positive integer")
        self.patience = patience
        self.best_loss = float('inf')
        self.counter = 0
        self.tolerance = 1e-5

    def update(self, loss: float) -> bool:
        if loss < self.best_loss - self.tolerance:
            self.best_loss = loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience