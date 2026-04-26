from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_transactions_topic: str = "transactions"
    kafka_predictions_topic: str = "predictions"

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "fraud-detection"

    feast_repo_path: str = "feast/feature_repo"

    redis_url: str = "redis://localhost:6379/0"
    postgres_url: str = "postgresql://fraud:fraud@localhost:5432/fraud"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    model_name: str = "fraud-ensemble"
    model_stage: str = "Production"


settings = Settings()
