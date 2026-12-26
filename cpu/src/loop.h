#pragma once
#include <algorithm>
#include "ebax/calls.h"

namespace ebax {

template <class Work>
ffi::Error parallel_for(size_t size, Work work) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t item = 0; item < size; item++) work(item);
    return ffi::Error::Success();
}

// Sets an array to 0, before threads add to it
template <typename Element>
void clear(Output<Element> output) {std::fill_n(output->typed_data(), output->element_count(), Element(0));}

}  // namespace ebax
