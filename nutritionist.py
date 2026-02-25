import sys
from recipes import Nutritionist


def print_report(user_ingredients):
    MODEL_PATH = 'data/voting_classifier_0.84392.sav'
    INGREDIENTS_PATH = 'data/epi_r_filtered.csv'
    PERCENTS_PATH = 'data/daily_values_percent.csv'

    nutritionist = Nutritionist(INGREDIENTS_PATH, PERCENTS_PATH, MODEL_PATH)

    forecast = nutritionist.get_forecast(user_ingredients)
    print(f'I. OUR FORECAST\n{forecast}\n')

    print('II. NUTRITION FACTS')
    nutritionist.print_nutrition_facts(user_ingredients)

    print(f'\nIII. TOP-3 SIMILAR RECIPES')

    for _, row in nutritionist.get_top_recipes(user_ingredients).iterrows():
        print(f'- {row['title'].rstrip(' ')}, rating: {row['rating']:.1f}, URL:\n {row['epicurious_url']}')


def main():
    try:
        arguments = sys.argv[1:]
        if len(arguments) == 0:
            raise Exception(f'Need list of ingredients')
        
        user_ingredients = [i.strip(',') for i in arguments]

        print_report(user_ingredients)
    except Exception as e:
        print(str(e))


if __name__ == '__main__':
    main()