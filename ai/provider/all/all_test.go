package all_test

import (
	"testing"

	"github.com/vinoMamba/pigo/ai/provider/all"
)

func TestBuiltinModels(t *testing.T) {
	models, err := all.BuiltinModels()
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := models.FindModel("openai", "gpt-4o-mini"); !ok {
		t.Fatal("missing openai/gpt-4o-mini")
	}
	if _, ok := models.FindModel("deepseek", "deepseek-v4-flash"); !ok {
		t.Fatal("missing deepseek/deepseek-v4-flash")
	}
	if _, ok := models.Provider("openai"); !ok {
		t.Fatal("missing openai provider")
	}
	if _, ok := models.Provider("deepseek"); !ok {
		t.Fatal("missing deepseek provider")
	}
	if n := len(models.AllModels()); n < 3 {
		t.Fatalf("AllModels() = %d, want >= 3", n)
	}
}
