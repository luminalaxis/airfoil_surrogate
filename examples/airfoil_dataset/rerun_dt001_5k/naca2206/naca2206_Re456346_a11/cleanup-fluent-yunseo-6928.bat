echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="C:\PROGRA~1\ANSYSI~1\v261\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "C:\PROGRA~1\ANSYSI~1\v261\fluent\ntbin\win64\tell.exe" yunseo 51813 CLEANUP_EXITING
timeout /t 1
"C:\PROGRA~1\ANSYSI~1\v261\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 28192) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 16304) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 24820) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 28600) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 6928) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 22136)
del "C:\Users\yunse\OneDrive\Desktop\artifitial intelligence\airfoil_surrogate\examples\airfoil_dataset\rerun_dt001_5k\naca2206\naca2206_Re456346_a11\cleanup-fluent-yunseo-6928.bat"
