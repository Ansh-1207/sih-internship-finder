import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase

# Load the database URL from the .env file
load_dotenv()
DATABASE_URL = os.environ.get("DATABASE_URL")

# Create the main engine for connecting to the database
engine = create_engine(DATABASE_URL)

# SessionLocal is the factory that will create our database sessions
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base is the class our database models will inherit from
class Base(DeclarativeBase):
    pass

# This is a dependency function that provides a database session to an API endpoint
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()