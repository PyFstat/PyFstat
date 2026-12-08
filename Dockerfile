FROM python:3.14-trixie

# Metadata shown on the GitHub Container registry package page, see
# https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry#labelling-container-images
LABEL org.opencontainers.image.source="https://github.com/PyFstat/PyFstat"
LABEL org.opencontainers.image.description="a python package for gravitational wave analysis with the F-statistic"
LABEL org.opencontainers.image.licenses="MIT"

WORKDIR /pyfstat-repo

# Install PyFstat and dependencies
COPY . .
RUN pip install .
