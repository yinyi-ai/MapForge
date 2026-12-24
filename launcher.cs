using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;
class Launcher {
    [STAThread] static int Main(string[] args) {
        var root=AppDomain.CurrentDomain.BaseDirectory;
        var info=new ProcessStartInfo(Path.Combine(root,"runtime","pythonw.exe"));
        info.WorkingDirectory=Path.Combine(root,"source");
        info.Arguments="-E -s -B run_web.py";
        foreach(var s in args) info.Arguments+=" \""+s.Replace("\"","\\\"")+"\"";
        info.UseShellExecute=false;
        info.CreateNoWindow=true;
        try {
            // Python owns the instance lock. Do not keep an idle launcher.
            using(var p=Process.Start(info)) {
                if(p.WaitForExit(800) && p.ExitCode!=0) {
                    MessageBox.Show("MapForge startup failed. Check runtime and source folders.");
                    return p.ExitCode;
                }
            }
            return 0;
        } catch(Exception ex){MessageBox.Show(ex.Message,"MapForge"); return 1;}
    }
}
