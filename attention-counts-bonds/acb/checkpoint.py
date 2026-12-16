"""Safe loader: custom Unpickler; every non-tensor global becomes an inert Stub (no file code executes)."""
import sys, zipfile, pickle, io, torch, collections
class Stub:
    _name='?'
    def __init__(self,*a,**k): self._args=a; self._kw=k
    def __setstate__(self, st): self._state=st
    def __call__(self,*a,**k): s=Stub(); s._name=self._name+'()'; s._args=a; return s
    def __repr__(self): return f"<{self._name} {getattr(self,'_state',getattr(self,'_args',None))!r}>"[:3000]
def stubclass(mod,name):
    return type(name,(Stub,),{'_name':f'{mod}.{name}'})
ALLOWED={('collections','OrderedDict'):collections.OrderedDict,
         ('torch._utils','_rebuild_tensor_v2'):torch._utils._rebuild_tensor_v2,
         ('torch._utils','_rebuild_parameter'):torch._utils._rebuild_parameter}
for st in ['FloatStorage','LongStorage','ByteStorage','DoubleStorage','IntStorage','BoolStorage','HalfStorage','BFloat16Storage']:
    ALLOWED[('torch',st)]=getattr(torch,st)
def load(p):
    z=zipfile.ZipFile(p); names=z.namelist()
    root=[n for n in names if n.endswith('data.pkl')][0].rsplit('/',1)[0]
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod,name) in ALLOWED: return ALLOWED[(mod,name)]
            return stubclass(mod,name)
        def persistent_load(self, pid):
            typ, storage_type, key, loc, numel = pid
            raw=z.read(f'{root}/data/{key}')
            dtype=storage_type(0).dtype if not isinstance(storage_type,type) or not issubclass(storage_type,Stub) else torch.uint8
            us=torch.UntypedStorage.from_buffer(raw, byte_order='little', dtype=torch.uint8) if raw else torch.UntypedStorage(0)
            return torch.storage.TypedStorage(wrap_storage=us, dtype=dtype, _internal=True)
    return U(io.BytesIO(z.read(f'{root}/data.pkl'))).load()
if __name__=="__main__":
    ck=load(sys.argv[1])
    print(type(ck))
    for k,v in ck.items():
        if isinstance(v,dict): print('KEY',k, '-> dict', len(v))
        else: print('KEY',k, '->', repr(v)[:2500])
