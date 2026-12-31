#include <iostream>
template <typename T>
T twice(T x) {
    return x + x;
}
void template_demo() {
    int answer = twice<int>(3);
    std::cout << "template=" << answer << '\n';
}
// T is chosen during compilation, here int.
#include <iostream>
namespace demo {
int add(int x, int y) {
    return x + y;
}
}
void scope_demo() {
    std::cout << "scope=" << demo::add(2, 3) << '\n';
}
// :: selects a name from its scope.
#include <iostream>
void increment(int &x) {
    x += 1;
}
void reference_demo() {
    int count = 4;
    increment(count);
    std::cout << "reference=" << count << '\n';
}
// & in a declaration creates a reference, an alias.
#include <iostream>
void auto_demo() {
    auto value = 1.25;
    auto count = 4;
    auto answer = value * count;
    std::cout << "auto=" << answer << '\n';
}
// value has type double, count has type int.
// Types stay fixed after inference.
// auto is not Python's dynamic typing.
#include <iostream>
#include <vector>
void vector_demo() {
    std::vector<float> values = {1.0f, 2.0f};
    values.push_back(3.0f);
    std::cout << "vector size=" << values.size() << '\n';
}
// vector owns storage and frees it on destruction.
// Indexing with [] does not check bounds.
// Growth can invalidate saved pointers/references.
int main() {
    template_demo(); scope_demo(); reference_demo(); auto_demo(); vector_demo();
}
