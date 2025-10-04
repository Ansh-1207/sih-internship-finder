from sqlalchemy import Column, Integer, String, Text
from app.database import Base # MODIFIED: Changed from .database to app.database

class Internship(Base):
    __tablename__ = "internships"
    internship_id = Column(Integer, primary_key=True, index=True)
    title = Column(String, index=True)
    description = Column(Text, nullable=True)
    department = Column(String, nullable=True)
    location = Column(String, nullable=True)
    required_skills = Column(String, nullable=True)

class Student(Base):
    __tablename__ = "students"
    student_id = Column(Integer, primary_key=True, index=True)
    name = Column(String)
    major = Column(String)
    skills = Column(String)
    interests = Column(String)

