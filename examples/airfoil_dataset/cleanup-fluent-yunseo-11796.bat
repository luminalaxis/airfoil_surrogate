echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="C:\PROGRA~1\ANSYSI~1\v261\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "C:\PROGRA~1\ANSYSI~1\v261\fluent\ntbin\win64\tell.exe" yunseo 51013 CLEANUP_EXITING
timeout /t 1
"C:\PROGRA~1\ANSYSI~1\v261\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 6564) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 11796) 
if /i "%LOCALHOST%"=="yunseo" (%KILL_CMD% 10516)
del "C:\airfoil_surrogate\examples\airfoil_dataset\cleanup-fluent-yunseo-11796.bat"
