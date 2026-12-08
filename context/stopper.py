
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
        for _ in range(8):
            if isinstance(loss, (bool, complex, str, bytes, bytearray, memoryview)):
                raise ValueError(f"EarlyStopper loss must be a real numeric scalar, got {loss!r}")
            if hasattr(loss, "ndim"):
                if loss.ndim != 0:
                    raise ValueError(f"EarlyStopper loss must be a real numeric scalar, got {loss!r}")
                dt_str = str(getattr(loss, "dtype", "")).lower()
                if "bool" in dt_str or "complex" in dt_str or "datetime" in dt_str or "timedelta" in dt_str:
                    raise ValueError(f"EarlyStopper loss must be a real numeric scalar, got {loss!r}")
                if type(loss).__name__ == "ndarray" or dt_str.startswith("torch."):
                    loss = loss.item()
                    continue
                break
            break
        if isinstance(loss, (bool, complex, str, bytes, bytearray, memoryview)) or type(loss).__name__ == "ndarray" or getattr(loss, "ndim", 0) != 0:
            raise ValueError(f"EarlyStopper loss must be a real numeric scalar, got {loss!r}")
        post_dt = str(getattr(loss, "dtype", "")).lower()
        post_cls = type(loss).__name__.lower()
        if (
            "bool" in post_dt or "complex" in post_dt or "datetime" in post_dt or "timedelta" in post_dt
            or (type(loss).__module__ == "numpy" and (post_cls.startswith(("bool", "complex", "datetime", "timedelta"))))
        ):
            raise ValueError(f"EarlyStopper loss must be a real numeric scalar, got {loss!r}")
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