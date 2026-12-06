from pydantic import BaseModel


class Title(BaseModel):
    name: str | list[str]


class Category(BaseModel):
    name: str | list[str]
