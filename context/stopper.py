
import math


class EarlyStopper:
    def __init__(self, patience: int = 5):
        if type(patience) is not int or patience < 1:
            raise ValueError("EarlyStopper patience must be a positive integer")
        self.patience = patience
        self.best_loss = float('inf')
        self.counter = 0
        self.tolerance = 1e-5

    def update(self, loss: float) -> bool:
        if isinstance(loss, bool) or not isinstance(loss, (int, float)):
            try:
                # Accept numpy/torch scalar numbers while rejecting bool/complex/non-numeric
                if str(getattr(loss, "dtype", "")) in ("bool", "torch.bool") or isinstance(loss, complex):
                    raise ValueError(f"EarlyStopper loss must be numeric, got {loss!r}")
                loss_f = float(loss)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"EarlyStopper loss must be a valid float, got {loss!r}") from error
        else:
            try:
                loss_f = float(loss)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"EarlyStopper loss must be a valid float, got {loss!r}") from error
        if math.isnan(loss_f):
            self.counter += 1
            return self.counter >= self.patience
        if loss_f < self.best_loss - self.tolerance:
            self.best_loss = loss_f
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience