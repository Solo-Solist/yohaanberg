-- Runs once, as superuser, when the data volume is first created.
-- Extensions required by the system of record (README R1).
CREATE EXTENSION IF NOT EXISTS btree_gist;
CREATE EXTENSION IF NOT EXISTS vector;
-- Prefect keeps its own metadata database (README R2), apart from business data.
CREATE DATABASE prefect;
-- MLflow keeps the trial registry's metadata in its own database (spec 08 s5.4).
-- On a data volume created before P2-08, run this statement once by hand.
CREATE DATABASE mlflow;
