Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
repoDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonw = repoDir & "\.venv\Scripts\pythonw.exe"
If fso.FileExists(pythonw) Then
    shell.CurrentDirectory = repoDir
    shell.Run """" & pythonw & """ -m local_transcriber", 0, False
Else
    shell.CurrentDirectory = repoDir
    shell.Run "uv run python -m local_transcriber", 1, False
End If
