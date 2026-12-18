# CadQuery 2.7 pins OCP below 7.9. Its compatible Linux wheels target x86-64.
ARG CAD_RENDER_PLATFORM=linux/amd64
FROM --platform=$CAD_RENDER_PLATFORM python:3.12-slim-bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 libgl1 libglib2.0-0 libxrender1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir cadquery==2.7.0 cadquery-ocp==7.8.1.1.post1
RUN python -c 'import cadquery as cq; cq.exporters.export(cq.Workplane("XY").box(1, 2, 3), "/tmp/smoke.step"); assert cq.importers.importStep("/tmp/smoke.step").solids().size() == 1' \
    && rm /tmp/smoke.step
