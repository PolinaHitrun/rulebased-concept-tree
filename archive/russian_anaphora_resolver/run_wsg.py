from flask import Flask,request
from archive.russian_anaphora_resolver.anaphora_main import *
from archive.russian_anaphora_resolver.lemmatizer import *

app = Flask(__name__)

app.register_blueprint(anaphora)

if __name__ == "__main__":
	app.run()