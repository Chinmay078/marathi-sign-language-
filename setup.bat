@echo off
echo Setting up Marathi Sign Language Environment...

echo Creating virtual environment...
python -m venv marathi_sign_env

echo Activating virtual environment...
call marathi_sign_env\Scripts\activate

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing setuptools first...
pip install setuptools wheel

echo Installing dependencies...
pip install -r requirements.txt

echo.
echo Environment setup complete!
echo To activate the environment in the future, run:
echo marathi_sign_env\Scripts\activate
echo.
echo To run the application:
echo python data_capture.py
echo.
pause 