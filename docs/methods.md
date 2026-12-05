# Built-in Methods

Lists, strings and dicts have methods, called as `value.name(args)`.
Negative indices count from the end. Methods that take a function call it
like any other function, so anonymous functions work well:
`xs.map(: x { return x * 2; })`.

## Lists

| Method                  | Description                                                    |
| ----------------------- | -------------------------------------------------------------- |
| `len()`                 | Number of elements                                             |
| `is_empty()`            | Whether there are none                                         |
| `push(x)`               | Append `x`                                                     |
| `pop()`                 | Remove and return the last element (error if empty)            |
| `insert(i, x)`          | Insert `x` before index `i`                                    |
| `remove(i)`             | Remove and return the element at `i`                           |
| `extend(seq)`           | Append every element of a list or tuple                        |
| `clear()`               | Remove every element                                           |
| `reverse()`             | Reverse in place                                               |
| `sort()`                | Sort in place (numbers, strings, bools, or lists element-wise) |
| `sort_by(f)`            | Sort in place by `f(x)`; stable                                |
| `sort_by_keys(keys)`    | Sort in place by the matching element of `keys`                |
| `sorted()`              | A sorted copy                                                  |
| `copy()`                | A shallow copy                                                 |
| `first()`, `last()`     | The first or last element, or `void`                           |
| `slice(start, end?)`    | The elements from `start` up to `end`; clamped, as in Python   |
| `contains(x)`           | Whether an element equals `x`                                  |
| `index_of(x)`           | Index of the first element equal to `x`, or `-1`               |
| `count(x)`              | Number of elements equal to `x`                                |
| `join(sep)`             | The elements as strings, separated by `sep`                    |
| `min()`, `max()`        | The smallest or largest element, or `void` if empty            |
| `min_by(f)`, `max_by(f)`| The element with the smallest or largest `f(x)`                |
| `sum()`                 | The sum of the elements (ints and floats)                      |
| `enumerate()`           | A list of `(index, element)` tuples                            |
| `zip(seq)`              | A list of `(a, b)` tuples, as long as the shorter              |
| `map(f)`                | A list of `f(x)` for each element                              |
| `filter(f)`             | A list of the elements for which `f(x)` is truthy              |
| `reduce(f, initial)`    | `f(f(initial, x0), x1)...`                                     |
| `flat_map(f)`           | The lists `f(x)` returns, joined                               |
| `each(f)`               | Call `f(x)` for each element                                   |
| `any(f)`, `all(f)`      | Whether `f(x)` holds for some or every element                 |
| `find(f)`               | The first element for which `f(x)` holds, or `void`            |
| `find_index(f)`         | Its index, or `-1`                                             |
| `group_by(f)`           | A dict from each `f(x)` to the list of elements giving it      |

## Strings

Indices count characters, not bytes.

| Method                         | Description                                      |
| ------------------------------ | ------------------------------------------------ |
| `len()`                        | Number of characters                             |
| `is_empty()`                   | Whether it is `""`                               |
| `upper()`, `lower()`           | Change case                                      |
| `trim()`, `trim_start()`, `trim_end()` | Remove surrounding whitespace            |
| `split(sep)`                   | A list of the parts between each `sep`           |
| `lines()`                      | A list of the lines                              |
| `chars()`                      | A list of the characters                         |
| `contains(s)`                  | Whether `s` occurs in it                         |
| `starts_with(s)`, `ends_with(s)` | Whether it starts or ends with `s`             |
| `find(s)`                      | Index of the first `s`, or `-1`                  |
| `replace(from, to)`            | Every `from` replaced by `to`                    |
| `repeat(n)`                    | `n` copies, joined                               |
| `pad_left(width, fill?)`, `pad_right(width, fill?)` | Pad to `width` with `fill` (default a space) |
| `slice(start, end?)`           | The characters from `start` up to `end`          |
| `to_int()`, `to_float()`       | Parse a number (surrounding whitespace allowed)  |

Strings compare by their text with `<`, `<=`, `>` and `>=`, and lists (or
tuples) element by element.

## Dicts

A dict entry holding a function shadows a built-in method of the same name.

| Method                  | Description                                                |
| ----------------------- | ---------------------------------------------------------- |
| `len()`, `is_empty()`   | Number of entries, whether there are none                  |
| `keys()`, `values()`    | A list of the keys or values                               |
| `items()`               | A list of `(key, value)` tuples                            |
| `contains(k)`           | Whether there is an entry for `k`                          |
| `get(k, default?)`      | The value for `k`, or `default` (`void` if not given)      |
| `get_or_set(k, default)`| The value for `k`, storing `default` first if there is none |
| `set(k, v)`             | Store `v` for `k`                                          |
| `remove(k)`             | Remove the entry for `k`, returning its value or `void`    |
| `merge(other)`          | A new dict with the entries of both; `other`'s win         |
| `update(other)`         | Add `other`'s entries in place                             |
| `copy()`                | A shallow copy                                             |
| `clear()`               | Remove every entry                                         |
| `each(f)`               | Call `f(key, value)` for each entry                        |
| `filter(f)`             | A dict of the entries for which `f(key, value)` holds      |
| `map_values(f)`         | A dict with each value `v` replaced by `f(v)`              |
