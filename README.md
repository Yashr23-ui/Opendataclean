---
title: OpenDataClean
emoji: 🧹
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

# OpenDataClean

A tabular data cleaning benchmark for autonomous AI agents.

## Overview

OpenDataClean is an OpenEnv-compatible environment where AI agents must clean messy business datasets through structured actions.

## Tasks

- **Easy**: Handle missing values and duplicates in an employee dataset
- **Medium**: Fix type errors, normalize categories, standardize dates in customer data  
- **Hard**: Clean and reconcile a multi-table business dataset (customers + sales)

## API Endpoints

- `GET /health` — Health check
- `GET /tasks` — List all tasks
- `POST /reset` — Reset environment for a task
- `POST /step` — Execute a cleaning action
- `POST /state` — Get current episode state

## Action Space

- `drop_duplicates`
- `fill_missing` (mean/mode)
- `cast_type` (int/float/str)
- `normalize_category`
- `standardize_date`
- `remove_outliers`
- `select_table` (hard task)
- `done`

## Setup
```bash
docker build -t opendataclean .
docker run -p 8000:8000 opendataclean
```

