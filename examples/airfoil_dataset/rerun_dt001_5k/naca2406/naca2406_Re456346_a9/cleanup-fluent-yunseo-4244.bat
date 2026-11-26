echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="C:\PROGRA~1\ANSYSI~1\v261\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "C:\PROGRA~1\ANSYSI~1\v261\fluent\ntbin\win64\tell.exe" yunseo 51877 CLEANUP_EXITING
timeout /t 1
"C:\PROGRA~1\ANSYSI~1\v261\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 27932) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 28272) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 25512) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 22348) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 4244) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 8136)
del "C:\Users\yunse\OneDrive\Desktop\artifitial intelligence\airfoil_surrogate\examples\airfoil_dataset\rerun_dt001_5k\naca2406\naca2406_Re456346_a9\cleanup-fluent-yunseo-4244.bat"
