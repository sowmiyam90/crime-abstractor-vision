import subprocess
import sys

def find_pyinstaller():
    try:
        # Try to get the path of pyinstaller
        result = subprocess.run([sys.executable, '-m', 'pip', 'show', 'pyinstaller'], capture_output=True, text=True)
        output = result.stdout
        
        # Check if pyinstaller is installed
        if 'Location:' in output:
            lines = output.splitlines()
            for line in lines:
                if 'Location:' in line:
                    location = line.split('Location: ')[1]
                    print(f"PyInstaller is located in: {location}")
                    return location
        else:
            print("PyInstaller is not installed.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    find_pyinstaller()
