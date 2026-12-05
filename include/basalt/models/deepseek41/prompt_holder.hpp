// include/basalt/models/deepseek41/prompt_holder.hpp - who holds the one set of short-prompt workspaces.
#pragma once

namespace basalt::models::deepseek41 {

/// The expert tier plans room for one set of short-prompt workspaces, so one session keeps them between its reads and a
/// session about to make workspaces of its own takes the set from whoever holds it. This is that one place. A session is
/// opaque here (a `void*`): the holder only orders the hand-off, it never dereferences.
class ShortPromptSlot {
public:
    /// The session holding the set, or nullptr when none does.
    void* holder() const { return holder_; }
    /// Whether `session` holds the set.
    bool held_by(const void* session) const { return session != nullptr && holder_ == session; }
    /// `session` now holds the set: its workspaces stand and the tier's plan includes them.
    void take(const void* session) { holder_ = const_cast<void*>(session); }
    /// `session` gives the set back. Another session's claim is left alone (the holder may have been taken meanwhile).
    void release(const void* session) {
        if (held_by(session)) holder_ = nullptr;
    }
    /// `session` is about to make workspaces of its own: -> the session holding the set, which must give it back first
    /// (nullptr when nobody holds it, or when `session` itself does). The slot is free once this returns.
    void* steal_from(const void* session) {
        if (holder_ == nullptr || holder_ == session) return nullptr;
        void* const prev = holder_;
        holder_ = nullptr;
        return prev;
    }

private:
    void* holder_ = nullptr;
};

}  // namespace basalt::models::deepseek41
