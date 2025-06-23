module gambits_api_context
   use iso_c_binding
   implicit none
   private

   type, public :: gambits_context_type
      !> verbosity level
      integer :: verbosity = 1
      !> ptr to cpp object
      type(c_ptr) :: ptr
   contains
      procedure :: setup
      procedure :: get_message
      procedure :: get_error
      procedure :: failed
      procedure :: set_printlevel
      procedure :: set_threshold
      procedure :: set_maxiter
      procedure :: delete
   end type gambits_context_type

   interface
      type(c_ptr) function SetupContext(prlev, maxit, thrP) bind(C, name="SetupContext")
         import :: c_size_t, c_double, c_ptr
         integer(c_size_t), value :: prlev
         integer(c_size_t), value :: maxit
         real(c_double), value :: thrP
      end function SetupContext

      logical(c_bool) function CheckError(ptr) bind(C, name="CheckError")
         import :: c_bool, c_ptr
         type(c_ptr), value :: ptr
      end function CheckError

      subroutine GetMessage(ptr, msg) bind(C, name="GetMessage")
         import :: c_ptr, c_char
         type(c_ptr), value :: ptr
         character(kind=c_char), dimension(*), intent(out) :: msg
      end subroutine GetMessage

      subroutine SetPrintLevel(ptr, prlev) bind(C, name="SetPrintLevel")
         import :: c_ptr, c_size_t
         type(c_ptr), value :: ptr
         integer(c_size_t), value :: prlev
      end subroutine SetPrintLevel

      subroutine SetMaxIter(ptr, maxit) bind(C, name="SetMaxIter")
         import :: c_ptr, c_size_t
         type(c_ptr), value :: ptr
         integer(c_size_t), value :: maxit
      end subroutine SetMaxIter

      subroutine SetThreshold(ptr, thrP) bind(C, name="SetThreshold")
         import :: c_ptr, c_double
         type(c_ptr), value :: ptr
         real(c_double), value :: thrP
      end subroutine SetThreshold

      subroutine GetError(ptr, err) bind(C, name="GetError")
         import :: c_ptr, c_char
         type(c_ptr), value :: ptr
         character(kind=c_char), intent(out) :: err(*)
      end subroutine GetError

      subroutine DeleteContext(ptr) bind(C, name="DeleteContext")
         import :: c_ptr
         type(c_ptr), value :: ptr
      end subroutine DeleteContext
   end interface

contains

   subroutine setup(self, verbosity, maxiter, threshold)
      class(gambits_context_type) :: self
      integer(c_size_t), intent(in) :: verbosity
      integer(c_size_t), intent(in), optional :: maxiter
      real(c_double), intent(in), optional :: threshold

      integer(c_size_t) :: maxit
      real(c_double) :: thres

      if (present(maxiter)) then
         maxit = maxiter
      else
         maxit = int(0, kind=c_size_t)
      end if

      if (present(threshold)) then
         thres = threshold
      else
         thres = real(0.0, kind=c_double)
      end if

      self%ptr = SetupContext(verbosity, maxit, thres)
   end subroutine setup

   subroutine get_message(self, msg)
      class(gambits_context_type) :: self
      character(len=:), allocatable, intent(out) :: msg
      character(kind=c_char, len= :), allocatable :: msg_tmp
      allocate(character(len=512) :: msg_tmp)
      call GetMessage(self%ptr, msg_tmp)
      call c_f_character(msg_tmp, msg)
   end subroutine get_message

   subroutine get_error(self, err)
      class(gambits_context_type) :: self
      character(len=:), allocatable, intent(out) :: err
      character(kind=c_char, len=:), allocatable :: err_tmp
      allocate(character(len=512) :: err_tmp)
      call GetError(self%ptr, err_tmp)
      call c_f_character(err_tmp, err)
   end subroutine get_error

   function failed(self) result(fail)
      class(gambits_context_type) :: self
      logical :: fail
      fail = CheckError(self%ptr)
   end function failed

   subroutine set_printlevel(self, prlev)
      class(gambits_context_type) :: self
      integer(c_size_t), intent(in) :: prlev
      call SetPrintLevel(self%ptr, prlev)
   end subroutine set_printlevel

   subroutine set_threshold(self, thrP)
      class(gambits_context_type) :: self
      real(c_double), intent(in) :: thrP
      call SetThreshold(self%ptr, thrP)
   end subroutine set_threshold

   subroutine set_maxiter(self, maxit)
      class(gambits_context_type) :: self
      integer(c_size_t), intent(in) :: maxit
      call SetMaxIter(self%ptr, maxit)
   end subroutine set_maxiter

   subroutine delete(self)
      class(gambits_context_type) :: self
      call DeleteContext(self%ptr)
   end subroutine delete

   subroutine c_f_character(rhs, lhs)
      character(kind=c_char), intent(in) :: rhs(*)
      character(len=:), allocatable, intent(out) :: lhs

      integer :: ii

      do ii = 1, huge(ii) - 1
         if (rhs(ii) == c_null_char) then
            exit
         end if
      end do
      allocate(character(len=ii-1) :: lhs)
      lhs = transfer(rhs(1:ii-1), lhs)

   end subroutine c_f_character

end module gambits_api_context
