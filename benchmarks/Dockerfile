FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS pytest
RUN pip install --no-cache-dir pytest==8.3.5 pluggy==1.5.0 iniconfig==2.0.0 packaging==24.2

FROM python:3.7.9-slim@sha256:6a8b802fa7091bd775d5045ef23672c96a594738fa3efe667c222bf2612e842f AS real-dependencies
COPY black-requirements.txt pysnooper-requirements.txt /tmp/
RUN pip install --no-cache-dir --no-deps -r /tmp/black-requirements.txt -r /tmp/pysnooper-requirements.txt

FROM real-dependencies AS real
COPY *_checks.py real_regression.py /harness/

FROM real AS holdout
COPY cookiecutter-requirements.txt /tmp/
RUN pip install --no-cache-dir --no-deps -r /tmp/cookiecutter-requirements.txt

FROM real-dependencies AS generalization
COPY generalization-requirements.txt /tmp/
RUN pip install --no-cache-dir --no-deps -r /tmp/generalization-requirements.txt
COPY *_checks.py real_regression.py /harness/
