from sandbox_tools import write_file, read_file, list_files, run_shell_command

print(write_file.invoke({"relative_path": "hello.txt", "content": "Testing sandboxed tools!"}))
print(read_file.invoke({"relative_path": "hello.txt"}))
print(list_files.invoke({"relative_path": "."}))
print(run_shell_command.invoke({"command": "echo Hello from shell"}))