Add-Type @"
using System;
using System.Text;
using System.Runtime.InteropServices;
public class W {
  public delegate bool EnumProc(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc cb, IntPtr l);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll")] public static extern int GetWindowTextW(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] public static extern int GetWindowTextLengthW(IntPtr h);
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("user32.dll")] public static extern int GetClassNameW(IntPtr h, StringBuilder s, int n);
  public static string Dump(uint want) {
    var sb = new StringBuilder();
    EnumWindows((h, l) => {
      uint pid; GetWindowThreadProcessId(h, out pid);
      if (pid == want && IsWindowVisible(h)) {
        int n = GetWindowTextLengthW(h);
        var t = new StringBuilder(n + 2); GetWindowTextW(h, t, t.Capacity);
        var c = new StringBuilder(256); GetClassNameW(h, c, 256);
        sb.AppendLine("visible hwnd=" + h + " class=" + c + " title=[" + t + "]");
      }
      return true;
    }, IntPtr.Zero);
    return sb.ToString();
  }
}
"@
$root = Split-Path $PSScriptRoot -Parent          # DesktopApp
$exe = Join-Path (Split-Path $root -Parent) "AngleDrop\AngleDrop.exe"   # 发布目录
$p = Start-Process -FilePath $exe -PassThru
Start-Sleep -Seconds 18
if ($p.HasExited) { "EXITED $($p.ExitCode)" }
else {
  "pid=$($p.Id)  mem={0:N0}MB" -f ((Get-Process -Id $p.Id).WorkingSet64 / 1MB)
  $kids = Get-CimInstance Win32_Process -Filter "ParentProcessId = $($p.Id)"
  $targets = @($p.Id) + ($kids | ForEach-Object { $_.ProcessId })
  foreach ($t in $targets) {
    $pr = Get-Process -Id $t -ErrorAction SilentlyContinue
    "--- pid=$t name=$($pr.ProcessName) mem={0:N0}MB title=[$($pr.MainWindowTitle)]" -f ($pr.WorkingSet64 / 1MB)
    [W]::Dump([uint32]$t)
  }
  Stop-Process -Id $p.Id -Force
}
