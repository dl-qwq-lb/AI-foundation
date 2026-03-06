import os

class Config:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    DATA_DIR = os.path.join(BASE_DIR, "..", "data")
    RULES_FILE = os.path.join(DATA_DIR, "rules.json")

    LOG_LEVEL = "INFO"   # 可设置为 DEBUG
