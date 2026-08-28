from sandbox_tools import resolve_safe_path

# Should work fine - normal relative path
print(resolve_safe_path("backend/main.py"))

# Should work fine - even nested
print(resolve_safe_path("frontend/src/App.js"))

# Should RAISE an error - trying to escape sandbox
try:
    print(resolve_safe_path("../../../Windows/System32/evil.txt"))
except ValueError as e:
    print("Correctly blocked:", e)

# Should RAISE an error - absolute path trying to point elsewhere
try:
    print(resolve_safe_path("C:\\Windows\\System32\\evil.txt"))
except ValueError as e:
    print("Correctly blocked:", e)