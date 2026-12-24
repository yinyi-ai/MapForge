"""Run the GDAL C API in a separate process to isolate GDAL's own native dependencies."""
import ctypes as c
from pathlib import Path
import sys, os

def convert(dll,src,out,target,kind):
    base=Path(dll).parent
    os.environ['PATH']=str(base)+os.pathsep+os.environ['PATH']
    for sub in ['share/proj','projdata','proj','']:
        path=base/sub
        if (path/'proj.db').is_file():
            os.environ['PROJ_DATA']=os.environ['PROJ_LIB']=str(path)
            break
    for sub in ['gdal-data','share/gdal','data']:
        if (base/sub).is_dir():
            os.environ['GDAL_DATA']=str(base/sub)
            break
    os.environ['PROJ_NETWORK']='OFF'
    os.environ['SHAPE_RESTORE_SHX']='YES'
    with os.add_dll_directory(str(base)):
        lib=c.CDLL(dll)
        P,S,I=c.c_void_p,c.c_char_p,c.c_int
        def bind(name,result,*args):
            fn=getattr(lib,name)
            fn.argtypes=list(args)
            fn.restype=result
            return fn
        bind('GDALAllRegister',None)()
        vec=kind=='vector'
        source=bind('GDALOpenEx',P,S,I,P,P,P)(src.encode(),4 if vec else 2,None,None,None)
        if not source:
            raise ValueError('input')
        params=['-t_srs',target]
        if vec:
            cmd='GDALVectorTranslate'
            params+=['-f','GeoJSON']
        else:
            cmd='GDALWarp'
            params+=['-of','GTiff','-r','near','-co','COMPRESS=DEFLATE','-co','TILED=YES','-co','BIGTIFF=IF_SAFER','-wm','96']
        argv=(S*(len(params)+1))(*[x.encode() for x in params],None)
        opt=bind(cmd+'AppOptionsNew' if not vec else cmd+'OptionsNew',P,c.POINTER(S),P)(argv,None)
        if not opt:raise ValueError('options')
        error=I()
        dst=bind(cmd,P,S,P,I,c.POINTER(P),P,c.POINTER(I))(out.encode(),None,1,(P*1)(source),opt,c.byref(error))
        close=bind('GDALClose',None,P)
        if dst:close(dst)
        close(source)
        bind(cmd+('OptionsFree' if vec else 'AppOptionsFree'),None,P)(opt)
        if not dst or error.value:raise ValueError('conversion')

if __name__=='__main__':
    convert(*sys.argv[1:])
