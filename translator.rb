require 'google-translate-free'

if ARGV.length != 3
  puts "Usage: ruby translator.rb '<text>' <from_lang> <to_lang>"
  exit 1
end

text = ARGV[0]
from_lang = ARGV[1].to_sym
to_lang = ARGV[2].to_sym

begin
  translated = Translate.translate(text, from_lang, to_lang)
  puts translated
rescue => e
  puts "Error: #{e.message}"
  exit 1
end
