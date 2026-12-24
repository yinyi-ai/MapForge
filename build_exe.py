"""Rebuild the Windows portable launcher using the included source and runtime."""
from pathlib import Path
import os
import subprocess

def main():
    here=Path(__file__).resolve().parent
    root=here.parent
    compiler=Path(os.environ["WINDIR"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    if not (root/"runtime/pythonw.exe").exists():
        raise FileNotFoundError("Keep the portable runtime beside the source folder")
    subprocess.run([str(compiler),"/nologo","/target:winexe","/out:"+str(root/"MapForge.exe"),
                    str(here/"launcher.cs")],check=True,cwd=here)

if __name__=="__main__":
    main()
