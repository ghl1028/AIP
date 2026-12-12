import traceback
from corr import parse_input, correlation

def main():
    try:
        x = input()
        y = input()

        x = parse_input(x)
        y = parse_input(y)

        if (len(x) != len(y)):
            print("Error: The two lists must have the same length.")
            return

        r = correlation(x, y)
        print(f"Correlation: {r:.2f}")

    except Exception as e:
        print("An error occurred:", e)
        traceback.print_exc()

if __name__ == "__main__":
    main()