import pickle, sys
ALLOWED = {('numpy.core.multiarray','_reconstruct'),('numpy._core.multiarray','_reconstruct'),('numpy','ndarray'),('numpy','dtype'),
           ('numpy.core.multiarray','scalar'),('numpy._core.multiarray','scalar'),('builtins','float'),('builtins','int'),('builtins','complex'),('_codecs','encode'),
           ('collections','OrderedDict'),('numpy','float64'),('numpy','int64')}
class U(pickle.Unpickler):
    def find_class(self, m, n):
        if (m,n) in ALLOWED: return super().find_class(m,n)
        raise pickle.UnpicklingError(f'blocked {m}.{n}')
def load(p): return U(open(p,'rb')).load()
