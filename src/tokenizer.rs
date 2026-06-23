use std::collections::HashMap;

#[derive(Default, Debug, Clone)]
pub struct CharacterTokenizer {
    char_to_id: HashMap<char, u32>,
    id_to_char: HashMap<u32, char>,
    pub vocab_size: usize,
    pub pad_id: u32,
    pub bos_id: u32,
    pub eos_id: u32,
}

impl CharacterTokenizer {
    pub fn new() -> Self {
        // Strict index anchoring:
        // Index 0: '_' (Padding)
        // Index 1: '<' (Beginning of Sequence)
        // Index 2: '>' (End of Sequence)
        // Indices 3-12: '0' through '9'
        let vocab: Vec<char> = vec![
            '_', '<', '>', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        ];
        let vocab_size = vocab.len();

        let mut char_to_id = HashMap::new();
        let mut id_to_char = HashMap::new();

        for (idx, &ch) in vocab.iter().enumerate() {
            char_to_id.insert(ch, idx as u32);
            id_to_char.insert(idx as u32, ch);
        }

        Self {
            char_to_id,
            id_to_char,
            vocab_size,
            pad_id: 0,
            bos_id: 1,
            eos_id: 2,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        text.to_lowercase()
            .chars()
            .filter_map(|c| self.char_to_id.get(&c).cloned())
            .collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        ids.iter()
            .filter_map(|id| self.id_to_char.get(id))
            .collect()
    }

    pub fn bos(&self) -> u32 {
        self.bos_id
    }
    pub fn eos(&self) -> u32 {
        self.eos_id
    }
}

