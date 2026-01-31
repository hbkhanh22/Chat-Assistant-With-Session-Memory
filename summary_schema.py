
from typing import List, Dict, Optional
from pydantic import BaseModel, Field
from datetime import datetime

# =========================
# SCHEMAS
# =========================

class UserProfile(BaseModel):
    user_id: str
    preferences: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)

class Topic(BaseModel):
    topic_name: str
    summary: str

class Entity(BaseModel):
    name: str
    type: str
    description: str

class SessionMemoryLLM(BaseModel):
    user_profile: UserProfile
    identified_entities: List[Entity] = Field(default_factory=list)
    topics_discussed: List[Topic] = Field(default_factory=list)
    actions: List[str] = Field(default_factory=list)
    message_summarized: str

class SessionMemory(BaseModel):
    session_id: str
    timestamp: datetime

    user_profile: UserProfile
    identified_entities: List[Entity]
    topics_discussed: List[Topic]
    actions: List[str]

    session_summary: str
    message_range_summarized: Dict[str, int]
