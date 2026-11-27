
import ahocorasick
import numpy as np
import jax
import jax.numpy as jnp


def byte_text_ocr(
    file_bytes: bytes,
    all_char_bytes: list[bytes],
    all_words: list[bytes],
    threshold: float = 0.97,
):
    # Align characters to normalized UTF-8 bytes
    byte_char_idx_mtx = align_bytes_to_chars(
        file_bytes,
        all_char_bytes,
    )

    # Identify chains of detected characters
    chains, indexed = identify_chains(
        data=byte_char_idx_mtx,
    )

    # Align all potential words to identified chains
    aligned_words, aligned_words_idx_ctlr = align_chains_to_words(
        chains,
        indexed,
        all_char_bytes,
        all_words,
        threshold,
    )

    return aligned_words, aligned_words_idx_ctlr


def align_bytes_to_chars(
    file_bytes: bytes,
    all_char_bytes: list[bytes],
) -> list[tuple[int, tuple[int, int]]]:
    """
    Identify all registered characters within
    normalized UTF-8 bytes.
    """

    # Create character lookup
    char_index = {
        char_bytes: i
        for i, char_bytes in enumerate(all_char_bytes)
    }

    byte_char_idx_mtx = []
    byte_start = 0

    # Decode normalized UTF-8 bytes once
    text = file_bytes.decode("utf-8")

    for char in text:

        char_bytes = char.encode("utf-8")
        byte_stop = byte_start + len(char_bytes)

        char_idx = char_index.get(char_bytes)

        if char_idx is not None:
            byte_char_idx_mtx.append(
                (char_idx, (byte_start, byte_stop))
            )

        byte_start = byte_stop

    return byte_char_idx_mtx


def identify_chains(
    data: list[tuple[int, tuple[int, int]]],
) -> tuple[list[list[int]], list]:
    """
    Identify chains of detected chars.

    Example:
        _helloworld_
    """

    # Data is already ordered by byte position
    indexed = data

    chains = []
    chain = []
    previous_stop = None

    for idx, (_, (start, stop)) in enumerate(indexed):

        if start != previous_stop:
            if chain:
                chains.append(chain)

            chain = []

        chain.append(idx)
        previous_stop = stop

    if chain:
        chains.append(chain)

    return chains, indexed


def create_word_index(
    all_words: list[bytes],
) -> dict:
    """
    Group words by byte length.

    Example:
        {
            3: [(0, b"was"), (2, b"ich")],
            6: [(1, b"wasser")],
        }
    """

    word_index = {}

    for i, word in enumerate(all_words):

        if not word:
            continue

        word_index.setdefault(
            len(word), []
        ).append((i, word))

    # Convert word groups to numerical matrices
    for word_length, items in word_index.items():

        word_indices = [
            item[0] for item in items
        ]

        word_mtx = np.frombuffer(
            b"".join(item[1] for item in items),
            dtype=np.uint8,
        ).reshape(-1, word_length)

        word_index[word_length] = (
            word_indices,
            word_mtx,
        )

    return word_index


def create_exact_word_index(
    all_words: list[bytes],
):
    """
    Create Aho-Corasick automaton for exact alignment.
    """

    automaton = ahocorasick.Automaton()

    word_index = {}

    for i, word in enumerate(all_words):

        if not word:
            continue

        # Latin-1 preserves the original byte positions
        # within the string-based automaton
        key = word.decode("latin-1")

        word_index.setdefault(key, []).append(i)

    for key, word_indices in word_index.items():

        automaton.add_word(
            key,
            (word_indices, len(key)),
        )

    if word_index:
        automaton.make_automaton()

    return automaton


def align_chains_to_words(
    chains: list[list[int]],
    indexed: list[tuple[int, tuple[int, int]]],
    all_char_bytes: list[bytes],
    all_words: list[bytes],
    threshold: float,
):
    """
    Align words and chars on identified strings.

    Example:
        _helloworld_ -> [_, hello, world, _]

    Preserve all potential word alignments.
    """

    aligned_words_idx_ctlr = []
    aligned_words = []

    # Create word indices once
    word_index = create_word_index(all_words)

    exact_word_index = create_exact_word_index(
        all_words,
    )

    for k, chain in enumerate(chains):

        if not chain:
            continue

        # Idxs of chars that create the detected chain
        sepparate_word_chars = [
            all_char_bytes[indexed[idx][0]]
            for idx in chain
        ]

        combined = b"".join(sepparate_word_chars)

        # Absolute byte position within normalized file
        chain_start = indexed[chain[0]][1][0]

        # Identify valid character boundaries
        char_boundaries = {0}
        byte_position = 0

        for char_bytes in sepparate_word_chars:

            byte_position += len(char_bytes)
            char_boundaries.add(byte_position)

        # Process byte stream
        _aligned_words_idx_ctlr, _aligned_words = process_byte_str(
            combined,
            chain_start,
            char_boundaries,
            word_index,
            exact_word_index,
            threshold,
        )

        aligned_words_idx_ctlr.extend(
            _aligned_words_idx_ctlr
        )

        aligned_words.extend(
            _aligned_words
        )

    return aligned_words, aligned_words_idx_ctlr


def process_byte_str(
    combined: bytes,
    chain_start: int,
    char_boundaries: set[int],
    word_index: dict,
    exact_word_index,
    threshold: float,
) -> tuple[list[tuple[int, int]], list[int]]:
    """
    Identify all potential word alignments.

    Example:
        combined = b"wassermann"

    Potential alignments:
        [
            (was_idx,    (0, 3)),
            (wasser_idx, (0, 6)),
            (er_idx,     (4, 6)),
            (mann_idx,   (6, 10)),
        ]
    """

    # Store all unique alignments
    detected = set()

    len_combined = len(combined)

    # EXACT ALIGNMENT
    # Identify all exact word matches in one pass

    if len(exact_word_index):

        for end, item in exact_word_index.iter(
            combined.decode("latin-1")
        ):

            word_indices, word_length = item

            stop = end + 1
            start = stop - word_length

            # Ensure valid character boundaries
            if start not in char_boundaries:
                continue

            if stop not in char_boundaries:
                continue

            for word_idx in word_indices:

                detected.add(
                    (
                        word_idx,
                        chain_start + start,
                        chain_start + stop,
                    )
                )

    # APPROXIMATE ALIGNMENT
    # Preserve all additional matches above threshold

    if threshold < 1.0:

        combined_mtx = np.frombuffer(
            combined,
            dtype=np.uint8,
        )

        for word_length, items in word_index.items():

            if word_length > len_combined:
                continue

            # Skip lengths where a single mismatch
            # would already violate the threshold
            if 1.0 - (1.0 / word_length) < threshold:
                continue

            word_indices, word_mtx = items

            # Identify all valid start positions
            start_positions = [
                start
                for start in sorted(char_boundaries)
                if start + word_length <= len_combined
                and start + word_length in char_boundaries
            ]

            if not start_positions:
                continue

            # Limit alignment matrix size
            window_batch_size = 128
            word_batch_size = 4096

            for window_offset in range(
                0,
                len(start_positions),
                window_batch_size,
            ):

                window_positions = start_positions[
                    window_offset:
                    window_offset + window_batch_size
                ]

                # CREATE MTX FOR CURRENT CHAIN STEPS
                positions = (
                    np.asarray(window_positions)[:, None]
                    + np.arange(word_length)[None, :]
                )

                chain_step_mtx = combined_mtx[positions]

                for word_offset in range(
                    0,
                    len(word_indices),
                    word_batch_size,
                ):

                    potential_word_match_mtx = word_mtx[
                        word_offset:
                        word_offset + word_batch_size
                    ]

                    # Calc all similarity scores
                    alignments = compute_best_alignment(
                        jnp.asarray(chain_step_mtx),
                        jnp.asarray(potential_word_match_mtx),
                    )

                    # Identify all valid alignments
                    # Exact matches are already collected
                    valid_alignments = (
                        (alignments >= threshold)
                        & (alignments < 1.0)
                    )

                    valid_rows, valid_cols = np.where(
                        np.asarray(valid_alignments)
                    )

                    # INSTANCE & CTLR
                    for i, j in zip(valid_rows, valid_cols):

                        word_idx = word_indices[
                            word_offset + int(j)
                        ]

                        start = window_positions[int(i)]
                        stop = start + word_length

                        detected.add(
                            (
                                word_idx,
                                chain_start + start,
                                chain_start + stop,
                            )
                        )

    # Sort alignments by absolute byte position
    def get_position(item):
        return item[1], item[2], item[0]

    aligned_words_ctlr = []
    aligned_words_idx = []

    for word_idx, start, stop in sorted(
        detected,
        key=get_position,
    ):

        aligned_words_idx.append(word_idx)

        aligned_words_ctlr.append(
            (start, stop)
        )

    return aligned_words_ctlr, aligned_words_idx


@jax.jit
def hamming_similarity(a, b):
    """
    Normalized positional byte similarity in [0, 1].
    """

    return jnp.mean(a == b)


@jax.jit
def compute_best_alignment(
    chain_step_mtx,
    potential_word_match_mtx,
):
    """
    Calc all similarity scores from each chain step
    to all potential word matches.

    Example input:

        chain_step_mtx = [
            [119, 97, 115],   # was
            [105, 99, 104],   # ich
        ]

        potential_word_match_mtx = [
            [119, 97, 115],   # was
            [105, 99, 104],   # ich
            [119, 101, 114],  # wer
        ]

    Example return:

        # was  ich  wer
        [
            [1.0, 0.0, 0.333333],
            [0.0, 1.0, 0.0],
        ]

    Return shape:
        (number_of_chain_steps, number_of_words)
    """

    def compute_chain_step_to_word(
        chain_step_mtx_item,
        potential_word_match_mtx_item,
    ):

        return hamming_similarity(
            a=chain_step_mtx_item,
            b=potential_word_match_mtx_item,
        )

    def compute_score(
        chain_step_mtx_item,
        potential_word_match_mtx,
    ):

        return jax.vmap(
            compute_chain_step_to_word,
            in_axes=(None, 0),
        )(
            chain_step_mtx_item,
            potential_word_match_mtx,
        )

    return jax.vmap(
        compute_score,
        in_axes=(0, None),
    )(
        chain_step_mtx,
        potential_word_match_mtx,
    )


if __name__ == "__main__":

    # HARDCODE CHARACTER DATA
    all_char_bytes = [
        b"a", b"b", b"c", b"d",
        b"e", b"f", b"g", b"h",
        b"i", b"j", b"k", b"l",
        b"m", b"n", b"o", b"p",
        b"q", b"r", b"s", b"t",
        b"u", b"v", b"w", b"x",
        b"y", b"z",
        b"_", b",", b" ", b".",
        "ä".encode("utf-8"),
        "ö".encode("utf-8"),
        "ü".encode("utf-8"),
        "ß".encode("utf-8"),
    ]

    # HARDCODE WORD DATA
    all_words = [
        b"was",
        b"wasser",
        b"er",
        b"mann",
        b"wassermann",
        b"hello",
        b"world",
        b"ich",
        b"habe",
        b"das",
        b"gemacht",
        b"dies",
        b"ist",
        b"ohne",
        b"leerzeichen",
        b"_",
        b",",
        "über".encode("utf-8"),
        "größer".encode("utf-8"),
    ]

    # HARDCODE NORMALIZED FILE DATA
    file_bytes = (
        "_helloworld_"
        "wassermann "
        "ichhabedasgemacht "
        "dies,ist,ohne_leerzeichen "
        "übergrößer"
    ).encode("utf-8")

    aligned_words, aligned_words_idx_ctlr = byte_text_ocr(
        file_bytes=file_bytes,
        all_char_bytes=all_char_bytes,
        all_words=all_words,
        threshold=0.97,
    )

    # Resolve word instances by index
    for word_idx, (start, stop) in zip(
        aligned_words,
        aligned_words_idx_ctlr,
    ):

        print(
            all_words[word_idx].decode("utf-8"),
            (start, stop),
            file_bytes[start:stop],
        )


























"""import re
import jax
import jax.numpy as jnp


def byte_text_ocr(
    file_bytes: bytes,
    all_char_bytes: list[bytes],
    all_words: list[bytes],
):
    byte_char_idx_mtx = align_bytes_to_chars(
        file_bytes,
        all_char_bytes,
    )

    chains, indexed = identify_chains(
        data=byte_char_idx_mtx,
    )

    aligned_words, aligned_words_idx_ctlr = align_chains_to_words(
        chains,
        indexed,
        all_char_bytes,
        all_words,
    )

    return aligned_words, aligned_words_idx_ctlr


def align_bytes_to_chars(
    file_bytes: bytes,
    all_char_bytes: list[bytes],
) -> list[tuple[int, tuple[int, int]]]:

    # Create matrix mapping byte positions to character indices
    byte_char_idx_mtx = []

    for i, char_bytes in enumerate(all_char_bytes):

        if not char_bytes:
            continue

        for match in re.finditer(
            re.escape(char_bytes),
            file_bytes,
        ):
            byte_start = match.start()
            byte_end = match.end()

            byte_char_idx_mtx.append(
                (i, (byte_start, byte_end))
            )

    # Return the matrix mapping byte positions to character indices
    return byte_char_idx_mtx


def identify_chains(
    data: list[tuple[int, tuple[int, int]]],
) -> tuple[list[list[int]], list]:
    
    Identify chains of detected chars
    for e.g. _helloworld_
    

    def get_start(item):
        return item[1][0]

    indexed = sorted(data, key=get_start)

    chains = []
    chain = []
    previous_stop = None

    for idx, (_, (start, stop)) in enumerate(indexed):

        if start != previous_stop:
            if chain:
                chains.append(chain)

            chain = []

        chain.append(idx)
        previous_stop = stop

    if chain:
        chains.append(chain)

    return chains, indexed


def align_chains_to_words(
    chains: list[list[int]],
    indexed: list[tuple[int, tuple[int, int]]],
    all_char_bytes: list[bytes],
    all_words: list[bytes],
):
    
    Align words and chars on identified strings.

    _helloworld_ -> [_, hello, world, _]
    

    aligned_words_idx_ctlr = []
    aligned_words = []

    # Group words by byte length once
    word_index = create_word_index(all_words)

    for k, chain in enumerate(chains):

        if not chain:
            continue

        # Idxs of chars that create the detected chain
        sepparate_word_chars = [
            all_char_bytes[indexed[idx][0]]
            for idx in chain
        ]

        combined = b"".join(sepparate_word_chars)

        # Absolute byte position within the original file
        chain_start = indexed[chain[0]][1][0]

        # Identify valid character boundaries
        char_boundaries = {0}
        byte_position = 0

        for char_bytes in sepparate_word_chars:
            byte_position += len(char_bytes)
            char_boundaries.add(byte_position)

        # Process byte stream
        _aligned_words_idx_ctlr, _aligned_words = process_byte_str(
            combined=combined,
            chain_start=chain_start,
            word_index=word_index,
            char_boundaries=char_boundaries,
        )

        aligned_words_idx_ctlr.extend(
            _aligned_words_idx_ctlr
        )

        aligned_words.extend(
            _aligned_words
        )

    return aligned_words, aligned_words_idx_ctlr


def create_word_index(all_words: list[bytes]) -> dict:
    
    Group words by byte length.

    Example return:

    {
        3: [
            (0, b"was"),
            (1, b"ich"),
        ],
        4: [
            (2, b"mann"),
        ],
        6: [
            (3, b"wasser"),
        ],
    }
    

    word_index = {}

    for i, word in enumerate(all_words):

        if not word:
            continue

        word_index.setdefault(
            len(word), []
        ).append((i, word))

    # Convert word groups to JAX matrices once
    for word_length, items in word_index.items():

        word_indices = [
            item[0] for item in items
        ]

        word_mtx = jnp.array(
            [list(item[1]) for item in items],
            dtype=jnp.uint8,
        )

        word_index[word_length] = (
            word_indices,
            word_mtx,
        )

    return word_index


def process_byte_str(
    combined: bytes,
    chain_start: int,
    word_index: dict,
    char_boundaries: set[int],
    threshold: float = 0.97,
) -> tuple[list[tuple[int, int]], list[int]]:
    
    Identify all potential word matches within a chain.

    Example:
        combined = b"wassermann"

    Return:
        aligned_words_ctlr = [
            (0, 3),   # was
            (0, 6),   # wasser
            (4, 6),   # er
            (6, 10),  # mann
        ]

        aligned_words_idx = [
            0, 1, 2, 3
        ]
    

    aligned_words_ctlr = []
    aligned_words_idx = []

    # Prevent repeated calculations for the same start position
    visited = set()

    # Prevent duplicate alignments
    detected = set()

    len_combined = len(combined)

    # Convert byte stream once
    combined_mtx = jnp.array(
        list(combined),
        dtype=jnp.uint8,
    )

    def recurse(start: int):

        # Stop recursion at the end of the chain
        if start >= len_combined:
            return

        # Only process valid character boundaries
        if start not in char_boundaries:
            return

        # Do not process the same position twice
        if start in visited:
            return

        visited.add(start)

        # Collect potential restart positions
        restart_positions = set()

        # Identify potential word matches that fit
        # within the remaining combined byte length
        for word_length, items in word_index.items():

            stop = start + word_length

            if stop > len_combined:
                continue

            if stop not in char_boundaries:
                continue

            word_indices, word_mtx = items

            # CREATE MTX FOR CURRENT CHAIN STEP
            chain_step_mtx = combined_mtx[
                start:stop
            ][None, :]

            # Calc all similarity scores from current
            # chain step to potential word matches
            alignments = compute_best_alignment(
                chain_step_mtx,
                word_mtx,
            )

            # Identify all valid alignments above threshold
            valid_alignments = get_valid_alignments(
                alignments,
                threshold,
            )

            valid_word_indices = jnp.where(
                valid_alignments[0]
            )[0].tolist()

            # INSTANCE & CTLR receive all valid alignments
            for j in valid_word_indices:

                word_idx = word_indices[j]

                byte_start = chain_start + start
                byte_stop = chain_start + stop

                alignment = (
                    word_idx,
                    byte_start,
                    byte_stop,
                )

                if alignment in detected:
                    continue

                detected.add(alignment)

                aligned_words_idx.append(word_idx)

                aligned_words_ctlr.append(
                    (byte_start, byte_stop)
                )

                # BREAK SLICE ITERATION
                # e.g. wassermann -> wasser -> mann
                restart_positions.add(stop)

        # RERUN PIPE
        # Recurse from every detected word end
        for restart_position in sorted(restart_positions):
            recurse(restart_position)

        # Continue across unknown characters
        # e.g. was -> ser -> er
        next_position = start + 1

        while next_position < len_combined:
            if next_position in char_boundaries:
                recurse(next_position)
                break

            next_position += 1

    # Start processing from the beginning of the chain
    recurse(0)

    return aligned_words_ctlr, aligned_words_idx


@jax.jit
def hamming_similarity(a, b):
    
    Normalized positional byte similarity in [0, 1].
    
    return jnp.mean(a == b)


@jax.jit
def compute_best_alignment(
    chain_pad_mtx,
    potentioal_word_match_pads,
):
    
    Calc all similarity scores from each chain step
    to all potential word matches.

    Example input:

        chain_pad_mtx = [
            [119, 97, 115],  # was
            [105, 99, 104],  # ich
        ]

        potentioal_word_match_pads = [
            [119, 97, 115],  # was
            [105, 99, 104],  # ich
            [119, 101, 114], # wer
        ]

    Example return:

        # was       ich       wer
        [
            [1.0,     0.0,      0.333333],
            [0.0,     1.0,      0.0],
        ]

    Return shape:
        (number_of_chain_steps, number_of_words)

    Note:
        Both matrices contain equal-length byte sequences.
        No actual padding is required anymore.
    

    def compute_chain_step_to_word(
        chain_pad_mtx_item,
        potentioal_word_match_pads_item,
    ):
        return hamming_similarity(
            a=chain_pad_mtx_item,
            b=potentioal_word_match_pads_item,
        )

    def compute_score(
        chain_pad_mtx_item,
        potentioal_word_match_pads,
    ):
        return jax.vmap(
            compute_chain_step_to_word,
            in_axes=(None, 0),
        )(
            chain_pad_mtx_item,
            potentioal_word_match_pads,
        )

    return jax.vmap(
        compute_score,
        in_axes=(0, None),
    )(
        chain_pad_mtx,
        potentioal_word_match_pads,
    )


@jax.jit
def get_valid_alignments(
    alignments: jnp.ndarray,
    threshold: float,
):
    
    Return all valid alignments.

    Example input:
        [
            [0.10, 0.98, 1.00],
            [0.20, 0.50, 0.99],
        ]

    threshold = 0.97

    Example return:
        [
            [False, True, True],
            [False, False, True],
        ]
    

    return alignments >= threshold


if __name__ == "__main__":

    # HARDCODE CHARACTER DATA
    # Replace later with Django Char instances
    all_char_bytes = [
        b"a", b"b", b"c", b"d",
        b"e", b"f", b"g", b"h",
        b"i", b"j", b"k", b"l",
        b"m", b"n", b"o", b"p",
        b"q", b"r", b"s", b"t",
        b"u", b"v", b"w", b"x",
        b"y", b"z",
        b"_", b",", b" ",
    ]

    # HARDCODE WORD DATA
    # Replace later with Django Word instances
    all_words = [
        b"was",
        b"wasser",
        b"er",
        b"mann",
        b"hello",
        b"world",
        b"ich",
        b"habe",
        b"das",
        b"gemacht",
        b"dies",
        b"ist",
        b"ohne",
        b"leerzeichen",
        b"_",
        b",",
    ]

    # HARDCODE FILE DATA
    file_bytes = (
        b"_helloworld_"
        b"wassermann "
        b"ichhabedasgemacht "
        b"dies,ist,ohne_leerzeichen"
    )

    aligned_words, aligned_words_idx_ctlr = byte_text_ocr(
        file_bytes=file_bytes,
        all_char_bytes=all_char_bytes,
        all_words=all_words,
    )

    # Resolve word instances by index
    for word_idx, (start, stop) in zip(
        aligned_words,
        aligned_words_idx_ctlr,
    ):
        print(
            all_words[word_idx],
            (start, stop),
            file_bytes[start:stop],
        )












"""







"""from typing import List
from typing import Union
import jax
import jax.numpy as jnp
from django.apps import apps
import re

from A_models.bit.utils import hamming_similarity
from code_admin.tuple.model import Tuple


def byte_text_ocr(file_bytes):
    byte_char_idx_mtx, all_char_bytes = align_bytes_to_chars(file_bytes)
    chains, indexed = identify_chains(data=byte_char_idx_mtx)
    aligned_words, aligned_words_idx_ctlr = align_chains_to_words(
        chains,
        indexed,
        all_char_bytes,
        all_words,
    )
    return aligned_words, aligned_words_idx_ctlr

def align_bytes_to_chars(file_bytes:bytes) -> List[Union[int, Tuple[int, int]]]:
    # getall single characters
    Char = apps.get_app_config('B_models').get_model('Char')

    # 
    all_char_bytes = []
    all_chars = Char.objects.all()
    for char in all_chars:
        # get byte layout from word
        _bytes = char.get_byte_layout()
        all_char_bytes.append(_bytes)

    # 
    byte_char_idx_mtx = []
    for i, char_bytes in enumerate(all_char_bytes):
        for match in re.finditer(re.escape(char_bytes), file_bytes):
            try:
                byte_start = match.start()
                byte_end = match.end()
                byte_char_idx_mtx.append(
                    (i, (byte_start, byte_end))
                )
            except Exception as e:
                print(f"Byte not found in character bytes", e)

    # Return the matrix mapping byte positions to character indices
    return byte_char_idx_mtx, all_char_bytes

    

def identify_chains(
    data: list[tuple[int, tuple[int, int]]],
) -> list[list[int]]:
    
    Identify chains of detected chars
    for e.g. _helloworld_
    
    
    def get_start(item):
        return item[1][1][0]
    
    indexed = sorted(enumerate(data), key=get_start)

    chains = []
    chain = []
    previous_stop = None

    for idx, (_, (start, stop)) in indexed:
        if start != previous_stop:
            if chain:
                chains.append(chain)

            chain = []

        chain.append(idx)
        previous_stop = stop

    if chain:
        chains.append(chain)

    return chains, indexed


def align_chains_to_words(
    chains: list[list[int]], # stores combined lists -> indices of indexed
    indexed: list[tuple[int, tuple[int, int]]], # sorted idx structs to char mapping (i, (byte_start, byte_end))
    all_char_bytes:list, # list byte each represent a char 
    all_words:list, # list of Word instances
) -> list[list[tuple[int, tuple[int, int]]]]:

    Ich lerne besser durch beispiele (direktes ziel)
    align wordand char on identified strings (_heloworld_ -> [_, hello, world, _])
    

    # use parts for Word instance ctlr (so we know the exact position of each identified word within the file) 
    # position of increase influences INSTANCE & CTLR section -> set for start
    TOTAL_BYTE_LEN_SUM = 0
    aligned_words_idx_ctlr = []
    aligned_words = []

    for k, chain in enumerate(chains):
        #alignments:list[tuple[int, tuple[int, int]]] = [] # (i, (byte_start, byte_end))

        # idxs of char that create the detected chain.item (e.g. _heloworld_)
        sepparate_word_chars = [all_char_bytes[indexed[idx][0]] for idx in chain]

        combined = b"".join(sepparate_word_chars)
        len_combined = len(combined)

        TOTAL_BYTE_LEN_SUM += len_combined

        # process bit stream
        _aligned_words_idx_ctlr, _aligned_words = process_byte_str(
            combined,
            len_combined,
            all_words,
            TOTAL_BYTE_LEN_SUM,
        )
        aligned_words_idx_ctlr.extend(_aligned_words_idx_ctlr)
        aligned_words.extend(_aligned_words)
        
    #
    return aligned_words, aligned_words_idx_ctlr





def process_byte_str(
    combined,
    len_combined,
    all_words,
    TOTAL_BYTE_LEN_SUM,
) -> Tuple[list[int], list[int]]:

    # CREATE MTX FOR EACH CHAIN
    chain_pad_mtx = [
        combined[:i] + b"".join(
            [
                b"0" 
                for _ in range(len_combined - i)
            ]
        ) for i in range(len_combined)  
    ]
    
    # Identify potential word matches that fit within the combined byte length
    potentioal_word_matches = [
        word 
        for word in all_words 
        if len(word.get_bytes()) <= len_combined
    ]

    # pad words len_combined
    potentioal_word_match_pads = [
        word + b"".join([
            b"0" 
            for _ in range(len_combined - len(word))
        ])
        for word in potentioal_word_matches 
    ]


    # calc all similarity scores from each chain step to all potential word matches
    alignments = compute_best_alignment(
        chain_pad_mtx, 
        potentioal_word_match_pads,
    )

    # identify all chain steps that have a valid alignment above the threshold
    # [len: [word scores] for len in chain_pad_mtx]
    max_scores = max_aligned_chain_step_to_word_idx(
        alignments=jnp.array(alignments),
        threshold=0.97,
    )


    # BREAK SLICE ITERATION: rerun same process for each threshold match (waserman -> mann) 

    # bring to same len 

    aligned_words_ctlr = []
    aligned_words_idx = []
    for i, item in enumerate(max_scores):
        # i = idx = (chain_pos = byte_start + i)
        # item = mtx cap either alignement score or None for all chain steps
        for j, score in enumerate(item):
            if score and score != -1:
                # Calculate the starting byte position of the matching word in the combined byte stream
                byte_start:int = TOTAL_BYTE_LEN_SUM - len_combined + i

                # Add j which represnets matching word index    
                aligned_words_idx.append(j)
                # Add byte_start which represents the starting position of the matching word in the combined byte stream
                aligned_words_ctlr.append(byte_start)

            else: pass


    # INSTANCE & CTLR receive word instances for each chain step that has a valid alignment
    aligned_words = []
    for i, item in enumerate(aligned_words_idx):
        # i = idx = (chain_pos = byte_start + i)
        # item = mtx cap either alignement score or None for all chain steps
        # add instance to alignemnt (order not important anymore)
        aligned_words.append(potentioal_word_matches[i])
        #


    # RERUN PIPE
    # Update the combined byte stream to start from the new byte_start position
    for word_byte_pos_ctlr in aligned_words_ctlr:
        # e.g. wassermann -> match @ wasser -> restart at mann
        new_combined = combined[word_byte_pos_ctlr:len(max_scores)]
        new_combined_len = len(new_combined)

        # recurse the process for the new combined byte stream starting from byte_start
        _aligned_words_ctlr, _aligned_words = process_byte_str(
            new_combined,
            new_combined_len,
            all_words,
            TOTAL_BYTE_LEN_SUM,
        )
        aligned_words_ctlr.extend(_aligned_words_ctlr)
        aligned_words.extend(_aligned_words)

    # return 
    return aligned_words_ctlr, aligned_words




@jax.jit
def compute_best_alignment(chain_pad_mtx, potentioal_word_match_pads):
    
    def vmap[F: Callable](
    fun: F,
    in_axes: int | None | Sequence[Any] = 0,
    out_axes: Any = 0,
    axis_name: AxisName | None = None,
    axis_size: int | None = None,
    spmd_axis_name: AxisName | tuple[AxisName, ...] | None = None,
    sum_match: bool = False

    Return
    list[alignement score frequency for all chain_pad_items * potentioal_word_match_pads]
    
    

    def compute_chain_step_to_word(chain_pad_mtx_item, potentioal_word_match_pads_item):
        return hamming_similarity(
            a=chain_pad_mtx_item, 
            b=potentioal_word_match_pads_item,
        )


    def compute_score(chain_pad_mtx_item, potentioal_word_match_pads):
        return jax.vmap(
            compute_chain_step_to_word,
            in_axes=(None, 0),
        )(chain_pad_mtx_item, potentioal_word_match_pads)
    

    # 
    return jax.vmap(
        compute_score,
        in_axes=(0, None)
    )(chain_pad_mtx, potentioal_word_match_pads)


@jax.jit
def max_aligned_chain_step_to_word_idx(
    alignments: jnp.ndarray,
    threshold: float,
):
    def valid_score(idx):
        return idx

    def invalid_score(idx):
        return jnp.full_like(idx, -1)

    @jax.vmap
    def get_scores(scores):
        idx = jnp.argmax(scores)

        return jax.lax.cond(
            scores[idx] >= threshold,
            valid_score,
            invalid_score,
            idx,
        )

    return get_scores(alignments)









if __name__ == "__main__":
    import django
    django.setup()
    Word = apps.get_app_config('B_models').get_model('Word')
    all_words = Word.objects.all()
    byte_text_ocr(
        file_bytes=
    )
        
    

"""
