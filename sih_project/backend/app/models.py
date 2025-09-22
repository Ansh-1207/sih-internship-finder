from sqlalchemy import Column, Integer, String, Text
from .database import Base # Import Base from your database.py file

# ====================================================================
#                           STUDENT MODEL
# ====================================================================
class Student(Base):
    __tablename__ = "students"
    
    student_id = Column(Integer, primary_key=True)
    student_name = Column(String, nullable=True) # Added this
    major = Column(String, nullable=True)
    interests = Column(Text, nullable=True)
    skills = Column(Text, nullable=True)
    achievements = Column(Text, nullable=True)  # Added this
    location = Column(String, nullable=True)  # <-- ADD THIS
    language = Column(String, nullable=True)  # <-- ADD THIS

# ====================================================================
#                          INTERNSHIP MODEL
# ====================================================================
class Internship(Base):
    __tablename__ = "internships"
    
    internship_id = Column(Integer, primary_key=True)
    title = Column(String)
    department = Column(String, nullable=True)   # Added this
    location = Column(String, nullable=True)     # Added this
    required_skills = Column(Text, nullable=True)
    description = Column(Text, nullable=True)
    source_site = Column(String, nullable=True)  # Added this
    language = Column(String, nullable=True)  # <-- ADD THIS