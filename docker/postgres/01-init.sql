-- Runs once, as superuser, when the data volume is first created.
-- Extensions required by the system of record (README R1).
CREATE EXTENSION IF NOT EXISTS btree_gist;
CREATE EXTENSION IF NOT EXISTS vector;
-- Prefect keeps its own metadata database (README R2), apart from business data.
CREATE DATABASE prefect;
