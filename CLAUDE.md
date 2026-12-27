# Humpbackers

## How to write code

Write code the way a careful human engineer would. These rules apply to all code in this repository.

- KISS: write the most straightforward solution that works. Avoid over-engineering and unnecessary complexity. Prefer readable code over clever code.
- YAGNI: build only what is needed now. No speculative features, options, or abstractions.
- SOLID: follow all five principles.
  - Single responsibility: each function, class, or module has one reason to change.
  - Open-closed: extend behaviour without rewriting code that works.
  - Liskov substitution: a subtype works anywhere its parent type does.
  - Interface segregation: keep interfaces small, so callers depend only on what they use.
  - Dependency inversion: core logic depends on abstractions, not on concrete details.
- When these conflict, KISS and YAGNI win: do not add an interface, layer, or pattern for SOLID's sake until there is a present need for it.

Before calling code finished, reread the diff against these rules and remove whatever breaks them.
