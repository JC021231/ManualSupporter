import os

from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

client = MongoClient(os.environ["MONGO_URL"])

collection  = client['mydb']['students']
print(collection)
collection.insert_many([{'student_name': 'Sample Student'},{'age':21}])
