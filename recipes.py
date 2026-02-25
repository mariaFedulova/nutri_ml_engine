import pandas as pd
import joblib
from sklearn.metrics import jaccard_score
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re

class Nutritionist:
    def __init__(self, ingredients_data, percents_data, model_path):
        self.ingredients_data = pd.read_csv(ingredients_data)
        self.percents_data = pd.read_csv(percents_data, index_col='name')
        self.model = joblib.load(model_path)

        non_ingredients = ['title', 'rating', 'epicurious_url']
        self.features = [col for col in self.ingredients_data.columns if not col in non_ingredients]

        mapping = {}

        for feature in self.features:
            words = re.split(r"\s*(?:/|or|and|,)\s*", feature.lower())

            for w in words:
                mapping[w] = feature

        self.mapping = mapping

    def get_mapped__(input_ingredients, mapping):
        found = []
        for i in input_ingredients:
            for k, v in mapping.items():
                if k == i.lower():
                    found.append(v)
        return found

    def get_forecast(self,  ingredients):
        mapped = Nutritionist.get_mapped__(ingredients, self.mapping)
        if len(mapped) != len(ingredients):
            raise Exception(f'Unknown ingredient(s)')
        
        X_input = pd.DataFrame(0, index=[0], columns=self.features)

        mapped = list(set(mapped))

        for i in mapped:
            X_input.loc[0, i] = 1

        prediction = self.model.predict(X_input)[0]

        forecasts = {
            'bad': 'You might find it tasty, but in our opinion, it is a bad idea to have a dish with that list of ingredients.',
            'so-so': 'This combination is just so-so — nothing special, but nothing terrible.',
            'great': 'This ingredient combo is a match made in heaven! It is great! Definitely worth trying.'
        }

        return forecasts[prediction]
    
    def print_nutrition_facts(self, ingredients):
        mapped = Nutritionist.get_mapped__(ingredients, self.mapping)
        if len(mapped) != len(ingredients):
            raise Exception(f'Unknown ingredient(s)')
        
        nutrients = self.percents_data.columns
        
        for i, ing in enumerate(ingredients):
            mapped_ing = mapped[i].replace('/', ' ')
            print(ing.capitalize())
            for n in nutrients:
                value = self.percents_data.loc[mapped_ing, n]
                if value != 0:
                    print(f'{n.capitalize()} - {int(value)}% of Daily Value')

    def get_top_recipes(self, ingredients):
        mapped = Nutritionist.get_mapped__(ingredients, self.mapping)
        if len(mapped) != len(ingredients):
            raise Exception(f'Unknown ingredient(s)')
        
        X_input = pd.DataFrame(0, index=[0], columns=self.features)

        mapped = list(set(mapped))

        for i in mapped:
            X_input.loc[0, i] = 1

        scores = []

        for _, row in self.ingredients_data[self.features].iterrows():
            score = jaccard_score(X_input.values.flatten(), row.values.flatten())
            
            scores.append(score)

        if len(scores) == 0:
            return None

        top_recipes = np.argsort(scores)[-3:][::-1]

        return self.ingredients_data.iloc[top_recipes][['title', 'rating', 'epicurious_url']]