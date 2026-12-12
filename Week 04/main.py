from embedding import load_vectors, cosine_similarity, analogy

def main():
    vectors = load_vectors("all_vectors.json")

    # 1) 코사인 유사도
    sim_kq = cosine_similarity(vectors["king"], vectors["queen"])
    print(f"\ncos(king, queen) = {sim_kq:.2f}\n")

    # 2) 아날로지
    tests = [
        (["king", "woman"], ["man"], "king - man + woman"),
        (["brother", "woman"], ["man"], "brother - man + woman"),
    ]

    for pos, neg, desc in tests:
        result = analogy(pos, neg, vectors, topn=1)
        word, score = result[0]
        print(f"{desc} → {word} ({score:.2f})")

if __name__ == "__main__":
    main()
