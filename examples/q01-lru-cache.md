<!-- Output of a real run, 2026-12-16 03:10 -->
# Pipeline trace: RAG B, Hybrid with Reranking

Question: **What happens when functools.lru_cache is used with maxsize=None?**

## 1. Processing

```text
30 pages -> 5036 clean blocks -> 874 chunks
chunk tokens: min 57, mean 286.9, max 382
example, library/functools: 148 blocks {'heading': 2, 'text': 105, 'sig': 16, 'code': 25} -> 25 chunks
chunks sha256: 9785e5d9c6ab4bdad436a85090c086c6a6d03496f7885e191e7e15c2ba9c433f
```

## 2. Indexing

```text
dense index: faiss, 874 vectors x 384, inner product on normalised vectors (cosine)
embedding model: BAAI/bge-small-en-v1.5 @ aa8f8b06
keyword index: BM25 over 874 chunks, 8680 different terms
reranker: Xenova/ms-marco-MiniLM-L-6-v2 @ a0914435
dense index matches the corpus checksum: yes
```

## 3. Retrieval

Total retrieval time: 5.6 s

### 3a. BM25 keyword search, top 20 (5 ms)

```text
question tokens: ['happens', 'functools.lru_cache', 'lru_cache', 'functools', 'is', 'used', 'with', 'maxsize', 'none']

   1.   34.5253  library/functools#004
   2.   25.6126  library/functools#008
   3.   24.2100  library/functools#005
   4.   24.1989  library/functools#007
   5.   20.4808  library/collections#043
   6.   20.3214  library/functools#000
   7.   18.0399  library/functools#006
   8.   17.6751  library/collections#042
   9.   13.7178  howto/descriptor#007
  10.   13.5209  howto/descriptor#011
  11.   12.4969  library/functools#014
  12.   12.3819  library/functools#021
  13.   11.9289  library/functools#002
  14.   11.8741  library/functools#020
  15.   11.5346  howto/functional#040
  16.   11.1402  howto/logging#025
  17.   10.9160  library/functools#017
  18.   10.5302  library/json#010
  19.   10.4765  library/functools#011
  20.   10.4089  howto/functional#039
```

### 3b. Dense vector search, top 20 (48 ms, in parallel with 3a)

```text
score = cosine similarity

   1.    0.8541  library/functools#005
   2.    0.8467  library/functools#004
   3.    0.8334  library/functools#008
   4.    0.8170  library/functools#007
   5.    0.8108  library/functools#006
   6.    0.7944  library/collections#044
   7.    0.7915  library/collections#043
   8.    0.7448  library/functools#000
   9.    0.7222  library/functools#002
  10.    0.7205  library/functools#003
  11.    0.7171  library/collections#045
  12.    0.6900  library/functools#001
  13.    0.6833  library/functools#010
  14.    0.6785  howto/descriptor#011
  15.    0.6752  library/functools#009
  16.    0.6712  library/concurrent.futures#009
  17.    0.6701  library/concurrent.futures#010
  18.    0.6651  tutorial/modules#012
  19.    0.6622  howto/functional#039
  20.    0.6596  howto/descriptor#002
```

### 3c. Reciprocal Rank Fusion, k = 60, top 20

```text
score = sum of 1 / (60 + rank)

   1.    0.0325  library/functools#004                    BM25 #1, dense #2
   2.    0.0323  library/functools#005                    BM25 #3, dense #1
   3.    0.0320  library/functools#008                    BM25 #2, dense #3
   4.    0.0312  library/functools#007                    BM25 #4, dense #4
   5.    0.0303  library/functools#006                    BM25 #7, dense #5
   6.    0.0303  library/collections#043                  BM25 #5, dense #7
   7.    0.0299  library/functools#000                    BM25 #6, dense #8
   8.    0.0282  library/functools#002                    BM25 #13, dense #9
   9.    0.0278  howto/descriptor#011                     BM25 #10, dense #14
  10.    0.0252  howto/functional#039                     BM25 #20, dense #19
  11.    0.0152  library/collections#044                  BM25 #-, dense #6
  12.    0.0147  library/collections#042                  BM25 #8, dense #-
  13.    0.0145  howto/descriptor#007                     BM25 #9, dense #-
  14.    0.0143  library/functools#003                    BM25 #-, dense #10
  15.    0.0141  library/functools#014                    BM25 #11, dense #-
  16.    0.0141  library/collections#045                  BM25 #-, dense #11
  17.    0.0139  library/functools#001                    BM25 #-, dense #12
  18.    0.0139  library/functools#021                    BM25 #12, dense #-
  19.    0.0137  library/functools#010                    BM25 #-, dense #13
  20.    0.0135  library/functools#020                    BM25 #14, dense #-
```

### 3d. Cross-encoder reranking (5.5 s)

```text
score = relevance logit, higher is better

   1.    7.0803  library/functools#005                    fused #2 (up 1)  -> sent to the model
   2.    6.3609  library/functools#004                    fused #1 (down 1)  -> sent to the model
   3.    5.6264  library/functools#008                    fused #3 (same)  -> sent to the model
   4.    4.4976  library/functools#000                    fused #7 (up 3)  -> sent to the model
   5.    4.0216  library/collections#043                  fused #6 (up 1)  -> sent to the model
   6.    3.7078  library/functools#007                    fused #4 (down 2)
   7.    3.5678  library/functools#006                    fused #5 (down 2)
   8.    3.5122  library/collections#044                  fused #11 (up 3)
   9.    1.0203  library/functools#002                    fused #8 (down 1)
  10.   -0.3087  library/functools#003                    fused #14 (up 4)
  11.   -0.3642  library/collections#045                  fused #16 (up 5)
  12.   -1.9146  library/functools#001                    fused #17 (up 5)
  13.   -2.0597  library/collections#042                  fused #12 (down 1)
  14.   -2.1296  howto/descriptor#011                     fused #9 (down 5)
  15.   -3.3237  howto/descriptor#007                     fused #13 (down 2)
  16.   -3.3274  howto/functional#039                     fused #10 (down 6)
  17.   -3.5546  library/functools#021                    fused #18 (up 1)
  18.   -3.6233  library/functools#020                    fused #20 (up 2)
  19.   -4.0292  library/functools#014                    fused #15 (down 4)
  20.   -4.0931  library/functools#010                    fused #19 (down 1)
```

## 4. Prompt

~~~~text
--- system ---
You answer questions about Python using only the numbered context passages in the user's message.

Rules:
- Use only facts stated in the context. Do not use outside knowledge, even if you are sure of it.
- After each statement, cite the passage it came from, like [1] or [2][3].
- If the context does not contain the answer, reply with exactly this sentence and nothing else: The provided context does not contain enough information to answer this question.
- Be concise: one short paragraph, plus a short code example only if it helps.

--- user ---
Context passages:

[1] Source: https://docs.python.org/release/3.13.18/library/functools.html#functools.lru_cache
functools — Higher-order functions and operations on callable objects > functools.lru_cache

If maxsize is set to None, the LRU feature is disabled and the cache can grow without bound.

If typed is set to true, function arguments of different types will be cached separately. If typed is false, the implementation will usually regard them as equivalent calls and only cache a single result. (Some types such as str and int may be cached separately even when typed is false.)

Note, type specificity applies only to the function’s immediate arguments rather than their contents. The scalar arguments, Decimal(42) and Fraction(42) are treated as distinct calls with distinct results. In contrast, the tuple arguments ('answer', Decimal(42)) and ('answer', Fraction(42)) are treated as equivalent.

The wrapped function is instrumented with a cache_parameters() function that returns a new dict showing the values for maxsize and typed. This is for information purposes only. Mutating the values has no effect.

To help measure the effectiveness of the cache and tune the maxsize parameter, the wrapped function is instrumented with a cache_info() function that returns a named tuple showing hits, misses, maxsize and currsize.

The decorator also provides a cache_clear() function for clearing or invalidating the cache.

The original underlying function is accessible through the __wrapped__ attribute. This is useful for introspection, for bypassing the cache, or for rewrapping the function with a different cache.

The cache keeps references to the arguments and return values until they age out of the cache or until the cache is cleared.

[2] Source: https://docs.python.org/release/3.13.18/library/functools.html#functools.lru_cache
functools — Higher-order functions and operations on callable objects > functools.lru_cache

@functools.lru_cache(user_function)

@functools.lru_cache(maxsize=128, typed=False)

Decorator to wrap a function with a memoizing callable that saves up to the maxsize most recent calls. It can save time when an expensive or I/O bound function is periodically called with the same arguments.

The cache is threadsafe so that the wrapped function can be used in multiple threads. This means that the underlying data structure will remain coherent during concurrent updates.

It is possible for the wrapped function to be called more than once if another thread makes an additional call before the initial call has been completed and cached.

Since a dictionary is used to cache results, the positional and keyword arguments to the function must be hashable.

Distinct argument patterns may be considered to be distinct calls with separate cache entries. For example, f(a=1, b=2) and f(b=2, a=1) differ in their keyword argument order and may have two separate cache entries.

If user_function is specified, it must be a callable. This allows the lru_cache decorator to be applied directly to a user function, leaving the maxsize at its default value of 128:

```
@lru_cache
def count_vowels(sentence):
    return sum(sentence.count(vowel) for vowel in 'AEIOUaeiou')
```

If maxsize is set to None, the LRU feature is disabled and the cache can grow without bound.

[3] Source: https://docs.python.org/release/3.13.18/library/functools.html#functools.lru_cache
functools — Higher-order functions and operations on callable objects > functools.lru_cache

Example of efficiently computing Fibonacci numbers using a cache to implement a dynamic programming technique:

```
@lru_cache(maxsize=None)
def fib(n):
    if n < 2:
        return n
    return fib(n-1) + fib(n-2)

>>> [fib(n) for n in range(16)]
[0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610]

>>> fib.cache_info()
CacheInfo(hits=28, misses=16, maxsize=None, currsize=16)
```

Added in version 3.2.

Changed in version 3.3: Added the typed option.

Changed in version 3.8: Added the user_function option.

Changed in version 3.9: Added the function cache_parameters()

[4] Source: https://docs.python.org/release/3.13.18/library/functools.html#module-functools
functools — Higher-order functions and operations on callable objects

# functools — Higher-order functions and operations on callable objects

Source code: Lib/functools.py

The functools module is for higher-order functions: functions that act on or return other functions. In general, any callable object can be treated as a function for the purposes of this module.

The functools module defines the following functions:

@functools.cache(user_function)

Simple lightweight unbounded function cache. Sometimes called “memoize”.

Returns the same as lru_cache(maxsize=None), creating a thin wrapper around a dictionary lookup for the function arguments. Because it never needs to evict old values, this is smaller and faster than @lru_cache with a size limit.

For example:

```
@cache
def factorial(n):
    return n * factorial(n-1) if n else 1

>>> factorial(10)   # no previously cached result, makes 11 recursive calls
3628800
>>> factorial(5)    # no new calls, just returns the cached result
120
>>> factorial(12)   # two new recursive calls, factorial(10) is cached
479001600
```

The cache is threadsafe so that the wrapped function can be used in multiple threads. This means that the underlying data structure will remain coherent during concurrent updates.

It is possible for the wrapped function to be called more than once if another thread makes an additional call before the initial call has been completed and cached.

Added in version 3.9.

[5] Source: https://docs.python.org/release/3.13.18/library/collections.html#ordereddict-examples-and-recipes
collections — Container datatypes > OrderedDict objects > OrderedDict Examples and Recipes

An OrderedDict would also be useful for implementing variants of @functools.lru_cache:

```
from collections import OrderedDict
from time import monotonic

class TimeBoundedLRU:
    "LRU Cache that invalidates and refreshes old entries."

    def __init__(self, func, maxsize=128, maxage=30):
        self.cache = OrderedDict()      # { args : (timestamp, result)}
        self.func = func
        self.maxsize = maxsize
        self.maxage = maxage

    def __call__(self, *args):
        if args in self.cache:
            self.cache.move_to_end(args)
            timestamp, result = self.cache[args]
            if monotonic() - timestamp <= self.maxage:
                return result
        result = self.func(*args)
        self.cache[args] = monotonic(), result
        if len(self.cache) > self.maxsize:
            self.cache.popitem(last=False)
        return result
```

---
Question: What happens when functools.lru_cache is used with maxsize=None?

~~~~

## 5. Answer

~~~~text
When `maxsize` is set to `None`, the LRU eviction policy is turned off, so the cache never discards old entries and can grow without bound [1][2].

Sources cited:
  [1] functools — Higher-order functions and operations on callable objects > functools.lru_cache
      https://docs.python.org/release/3.13.18/library/functools.html#functools.lru_cache
  [2] functools — Higher-order functions and operations on callable objects > functools.lru_cache
      https://docs.python.org/release/3.13.18/library/functools.html#functools.lru_cache
~~~~

```text
model openai/gpt-oss-120b, temperature 0, seed 42, reasoning effort low
latency 1.73 s, requests 1, tokens 1741 in / 74 out, finish: stop
requests left today: 97
```
