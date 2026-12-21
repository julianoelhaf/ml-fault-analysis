"""Optional evidence for the ISGT regression stack."""
import os
import platform

import numpy as np
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_info


class RecordingRegression(LinearRegression):
    """Retain the exact out-of-fold features passed to the final regression."""

    def fit(self, X, y, sample_weight=None):
        self.oof_ = np.array(X, copy=True)
        return super().fit(X, y, sample_weight=sample_weight)


def enable(stack):
    final = stack.final_estimator
    if type(final) is not LinearRegression or stack.passthrough or stack.cv is not None:
        raise ValueError("Expected the ISGT linear stack with default inner folds")
    stack.set_params(final_estimator=RecordingRegression(**final.get_params()))


def collect(stack, train, test, x_test, prediction, scaler):
    final = stack.final_estimator_
    names = [name for name, _ in stack.estimators]
    base = stack.transform(x_test)
    if (final.oof_.shape != (len(train), len(names))
            or base.shape != (len(test), len(names))
            or not np.isfinite(final.oof_).all()
            or not np.isfinite(base).all()
            or not np.isfinite(prediction).all()
            or not np.allclose(base @ final.coef_ + final.intercept_, prediction,
                               rtol=1e-12, atol=1e-12)):
        raise ValueError("Inconsistent stacking evidence")
    arrays = dict(train=train, test=test, names=np.asarray(names),
                  inner_oof=final.oof_.T, base=base, coef=final.coef_,
                  intercept=final.intercept_, mean=scaler.mean_, scale=scaler.scale_)
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            cpu = next((line.partition(":")[2].strip() for line in stream
                        if line.startswith("model name")), cpu)
    except OSError:
        pass
    environment = dict(cpu=cpu, machine=platform.machine(),
                       requested_cpus=os.getenv("SLURM_CPUS_PER_TASK"),
                       pools=[{k: p.get(k) for k in ("internal_api", "version",
                              "architecture", "num_threads", "threading_layer")}
                              for p in threadpool_info()])
    return arrays, environment
